"""A chimol viewer for programs: run commands, get results, render, inspect.

::

    from chimol.agent import Session

    s = Session()                               # no window; offscreen GPU
    r = s.run("fetch 1crn; as cartoon; color ss; orient")
    r.ok, r.errors                              # True, []
    s.run("count_atoms name CA").value          # 46
    s.render("crn.png", 800, 600)               # the window's renderer, offscreen
    s.state()["objects"]                        # [{'name': '1crn', 'atoms': 327, ...}]

The viewer is the real one -- the same ``Viewer``, host services and command
layer the desktop window builds -- drawing on rendercanvas' offscreen canvas, so
a render here is the picture the window would show. Where no GPU adapter exists
the session falls back to the scene sink: every command still runs, and
:meth:`Session.render` says it cannot draw rather than writing a blank file.

:meth:`Session.attach` wraps a viewer that already exists (the window the user
is looking at), which is how :mod:`.bridge` serves the same calls.
"""
from __future__ import annotations

import contextlib
import io
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .jsonable import jsonable

logger = logging.getLogger(__name__)

#: Default offscreen size, in pixels.
DEFAULT_SIZE = (1024, 768)


@dataclass
class Result:
    """What running one command line produced.

    Attributes
    ----------
    ok : bool
        No statement reported an error.
    messages, errors : list of str
        What the prompt would have shown, in order.
    values : list of dict
        ``{"command": name, "value": ...}`` for every command that returned
        something, JSON-safe (large arrays summarised).
    elapsed : float
        Wall time in seconds.
    files : list of str
        Files the run wrote: every path a message names that exists and was
        modified during the run (a ``movie`` folder contributes its new
        frames). What an agent needs to hand a result on without guessing
        where ``png fig`` put ``fig.png``.
    """

    ok: bool
    messages: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    values: list[dict[str, Any]] = field(default_factory=list)
    elapsed: float = 0.0
    files: list[str] = field(default_factory=list)

    @property
    def value(self) -> Any:
        """The last returned value, or ``None``."""
        return self.values[-1]["value"] if self.values else None

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready form."""
        return {"ok": self.ok, "messages": self.messages, "errors": self.errors,
                "values": self.values, "files": self.files,
                "elapsed": round(self.elapsed, 4)}


#: Path-like tokens in a message: absolute (``C:\\`` too), ``~``, or relative with a suffix.
_PATH = re.compile(r"""(?:(?<=\s)|^|(?<=[:'"(]))((?:/|~/|[A-Za-z]:[\\/])[^\s'"(),;]+|[\w.\-/]+\.[A-Za-z0-9]{2,6})""")


def written_files(messages: list[str], since: float, cwd: Path | None = None) -> list[str]:
    """The files *messages* name that exist and changed at or after *since*.

    Parameters
    ----------
    messages : list of str
    since : float
        A ``time.time()`` stamp; a file older than this was not written now.
    cwd : Path, optional
        What relative names resolve against.
    """
    cwd = cwd or Path.cwd()
    found: list[str] = []
    slack = since - 1.0  # coarse filesystem timestamps
    for text in messages:
        for token in _PATH.findall(text):
            token = token.rstrip(".:")
            path = Path(token).expanduser()
            if not path.is_absolute():
                path = cwd / path
            try:
                if path.is_file() and path.stat().st_mtime >= slack:
                    candidates = [path]
                elif path.is_dir():
                    candidates = sorted(p for p in path.iterdir()
                                        if p.is_file() and p.stat().st_mtime >= slack)
                else:
                    continue
            except OSError:
                continue
            for item in candidates:
                name = str(item.resolve())
                if name not in found:
                    found.append(name)
    return found


def _statements(script: str) -> list[str]:
    """Split a script into lines; ``#`` comments and blank lines dropped.

    Continuations and ``python ... python end`` blocks are the command layer's
    business (:meth:`Cmd.do` keeps their state), so lines are passed on whole.
    """
    out = []
    for raw in script.splitlines():
        if raw.strip().startswith("#") or not raw.strip():
            continue
        out.append(raw)
    return out


class Session:
    """A headless chimol viewer with a structured interface.

    Parameters
    ----------
    size : tuple of int, optional
        Offscreen canvas size; also the default :meth:`render` size.
    gpu : bool, optional
        Draw on the GPU (offscreen canvas). ``False`` builds the scene sink only:
        faster to start, cannot render.
    plugins : bool, optional
        Load chimol's plugins (``CHIMOL_PLUGINS`` still narrows them).
    """

    def __init__(self, size: tuple[int, int] = DEFAULT_SIZE, *, gpu: bool = True,
                 plugins: bool = True) -> None:
        import os

        from ..commands import Cmd
        from ..core.viewer import HeadlessViewer
        from ..hosts.base import ViewerHost

        if not plugins:
            os.environ.setdefault("CHIMOL_PLUGINS", "none")
        factory = None
        if gpu:
            try:
                from ..hosts.native.canvas import renderer_factory

                factory = renderer_factory(backend="offscreen", size=tuple(size))
            except Exception:  # noqa: BLE001 - no rendercanvas: commands still run
                logger.warning("no offscreen canvas; rendering disabled", exc_info=True)
        viewer = HeadlessViewer(renderer_factory=factory) if factory else HeadlessViewer()
        host = ViewerHost(viewer)
        cmd = Cmd(host)
        host.cmd = cmd
        self._init(viewer, cmd, size=size)

    @classmethod
    def attach(cls, viewer, cmd, size: tuple[int, int] | None = None) -> "Session":
        """Wrap an existing viewer and command layer (a window, a notebook).

        Messages still reach whatever callbacks the host installed -- the user
        sees an agent's commands in the prompt's log.
        """
        self = cls.__new__(cls)
        if size is None:
            gpu = getattr(getattr(viewer, "renderer", None), "_gpu", None)
            size = (int(gpu.width), int(gpu.height)) if gpu is not None else DEFAULT_SIZE
        self._init(viewer, cmd, size=size)
        return self

    def _init(self, viewer, cmd, *, size) -> None:
        self.viewer = viewer
        self.cmd = cmd
        self.size = (int(size[0]), int(size[1]))

    # -- running -------------------------------------------------------------

    def run(self, script: str, *, stop_on_error: bool = False) -> Result:
        """Run one or more command lines; return what they said and returned.

        Parameters
        ----------
        script : str
            Command lines, ``;``- or newline-separated, PyMOL syntax (and Python,
            as at the prompt).
        stop_on_error : bool, optional
            Stop at the first line that reports an error.
        """
        start = time.perf_counter()
        wall = time.time()
        with self.cmd.capture() as heard:
            for line in _statements(script):
                before = len(heard.errors)
                printed = io.StringIO()
                try:
                    # Python at the prompt (`iterate ..., print(resn)`, `/x`)
                    # answers by printing; on a pipe that went to stderr and
                    # an agent never saw it. It is part of the answer.
                    with contextlib.redirect_stdout(printed):
                        self.cmd.do(line)
                except Exception as exc:  # noqa: BLE001 - reported, not raised
                    heard.add("error", f"{type(exc).__name__}: {exc}")
                for text in printed.getvalue().splitlines():
                    if text.strip():
                        heard.add("message", text)
                if stop_on_error and len(heard.errors) > before:
                    break
        return Result(
            ok=not heard.errors,
            messages=list(heard.messages),
            errors=list(heard.errors),
            values=[{"command": n, "value": jsonable(v)} for n, v in heard.values],
            elapsed=time.perf_counter() - start,
            files=written_files(heard.messages, wall),
        )

    def run_file(self, path: str | Path, *, stop_on_error: bool = False) -> Result:
        """Run a ``.cml``/``.pml`` script (``@file`` semantics, relative paths
        resolved against the script's folder)."""
        path = Path(path).expanduser().resolve()
        return self.run(f"@{path}", stop_on_error=stop_on_error)

    # -- rendering -----------------------------------------------------------

    @property
    def can_render(self) -> bool:
        """Whether a GPU renderer is attached (not the scene sink)."""
        return getattr(self.viewer.renderer, "_gpu", None) is not None

    def render(self, path: str | Path | None = None, width: int | None = None,
               height: int | None = None, *, supersample: int = 2,
               transparent: bool = False, ray: bool = False):
        """Render the current view offscreen.

        Parameters
        ----------
        path : str or Path, optional
            Write a PNG here as well.
        width, height : int, optional
            Pixels; default the session size (one alone keeps its aspect).
        supersample : int, optional
            ``s x s`` samples per pixel.
        transparent : bool, optional
            RGBA with the background at alpha 0.
        ray : bool, optional
            Ray-trace (``png ..., ray=1``: shadows, the tracer's look) instead
            of rasterising.

        Returns
        -------
        numpy.ndarray
            ``(h, w, 3|4)`` uint8.

        Raises
        ------
        RuntimeError
            No GPU renderer (``gpu=False``, or no adapter).
        """
        renderer = self.viewer.renderer
        if not self.can_render:
            raise RuntimeError("this session has no GPU renderer; it cannot draw")
        w, h = width, height
        if w is None and h is None:
            w, h = self.size
        elif w is None:
            w = round(h * self.size[0] / self.size[1])
        elif h is None:
            h = round(w * self.size[1] / self.size[0])
        try:
            self.viewer.update_view()
        except Exception:  # noqa: BLE001 - render what is there
            logger.debug("update_view before render failed", exc_info=True)
        if ray:
            return self._ray(path, int(w), int(h), transparent=bool(transparent))
        image = renderer.export_image(int(w), int(h), supersample=max(int(supersample), 1),
                                      transparent=bool(transparent))
        if image is None:
            raise RuntimeError("the renderer returned no image")
        if path is not None:
            from ..render.export import write_png

            path = Path(path).expanduser()
            path.parent.mkdir(parents=True, exist_ok=True)
            write_png(path, image)
        return image

    def _ray(self, path, w: int, h: int, *, transparent: bool):
        """Trace through the ``png ..., ray=1`` command and read the file back."""
        import tempfile

        from PIL import Image

        target = Path(path).expanduser() if path is not None else \
            Path(tempfile.mkdtemp(prefix="chimol_ray_")) / "ray.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        result = self.run(f'png "{target}", {w}, {h}, ray=1, transparent={int(transparent)}')
        if not result.ok or not target.exists():
            raise RuntimeError("ray trace failed: " + "; ".join(result.errors or ["no file"]))
        image = np.asarray(Image.open(target))
        if path is None:
            target.unlink(missing_ok=True)
            target.parent.rmdir()
        return image

    def render_png(self, width: int | None = None, height: int | None = None,
                   **kwargs) -> bytes:
        """:meth:`render`, encoded as PNG bytes."""
        import io

        from PIL import Image

        image = self.render(None, width, height, **kwargs)
        buf = io.BytesIO()
        Image.fromarray(image).save(buf, format="PNG")
        return buf.getvalue()

    # -- inspecting ----------------------------------------------------------

    def _quiet(self, line: str):
        """Run *line* for its value, without echoing to the prompt."""
        message, error = self.cmd._message_callback, self.cmd._error_callback
        self.cmd._message_callback = self.cmd._error_callback = None
        try:
            with self.cmd.capture() as heard:
                self.cmd.do(line)
        finally:
            self.cmd._message_callback, self.cmd._error_callback = message, error
        values = heard.values
        return values[-1][1] if values else None

    def state(self) -> dict[str, Any]:
        """A JSON snapshot: objects, named selections, view, frame.

        What an agent needs to know before deciding the next command -- the
        names it can refer to and what each holds -- without parsing a log.
        """
        viewer = self.viewer
        objects = []
        try:
            listed = viewer.list_objects()
        except Exception:  # noqa: BLE001
            listed = []
        for obj in listed:
            name = str(obj.get("name") or obj.get("id", ""))
            row = {
                "name": name,
                "id": obj.get("id"),
                "visible": bool(obj.get("visible", True)),
                "group": obj.get("group"),
                "source": obj.get("source_path"),
            }
            if obj.get("has_geometry"):
                try:
                    row["atoms"] = jsonable(self._quiet(f"count_atoms {name}"))
                except Exception:  # noqa: BLE001
                    pass
            objects.append(row)
        selections = {}
        for key in dict(getattr(self.cmd, "_named_selections", {}) or {}):
            try:
                atoms = jsonable(self._quiet(f"count_atoms {key}"))
            except Exception:  # noqa: BLE001
                atoms = None
            selections[str(key)] = {"atoms": atoms}
        out: dict[str, Any] = {
            "objects": objects,
            "selections": selections,
            "active": jsonable(getattr(viewer, "get_active_object_id", lambda: None)()),
            "size": list(self.size),
            # Relative paths in `load`/`png`/`save` resolve against this.
            "cwd": str(Path.cwd()),
            "can_render": self.can_render,
        }
        try:
            out["view"] = jsonable(list(viewer.get_view_state()))
        except Exception:  # noqa: BLE001
            pass
        try:
            out["frame"] = {"current": int(viewer.get_current_frame()),
                            "count": int(viewer.get_total_frames())}
        except Exception:  # noqa: BLE001
            pass
        return out

    def commands(self, filter: str = "") -> list[dict[str, Any]]:
        """The command catalog; see :func:`.catalog.catalog`."""
        from .catalog import catalog

        return catalog(self.cmd, filter)

    def describe(self, name: str) -> dict[str, Any] | None:
        """One command in full; see :func:`.catalog.describe`."""
        from .catalog import describe

        return describe(self.cmd, name)

    def close(self) -> None:
        """Release the canvas."""
        close = getattr(self.viewer.renderer, "close", None)
        if callable(close):
            try:
                close()
            except Exception:  # noqa: BLE001
                pass
