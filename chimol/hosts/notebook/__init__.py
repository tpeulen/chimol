"""Portable notebook output using Chimol's existing Pyodide/WebGPU host.

No IPython, widget extension, local server or desktop toolkit is required to
build the output. IPython discovers ``_repr_html_`` when displaying the object.
"""
from __future__ import annotations

import base64
import hashlib
import html
import io
import json
import pathlib
import re
import tempfile
import zipfile
from collections.abc import Iterable
from urllib.parse import urlsplit

__all__ = ["NotebookViewer"]

_ARCHIVE_ROOT = "chimol/hosts/notebook"


class NotebookViewer:
    """An interactive Chimol viewer displayed as a notebook cell's output.

    Files and commands are queued in Python, then replayed by the real viewer
    in a browser. Each display is an independent snapshot: modifying this
    object affects its *next* display, not an already displayed frame.

    ``NotebookViewer('protein.pdb', commands='as cartoon')`` opens a local
    structure. ``NotebookViewer().fetch('1crn')`` fetches through Chimol's
    usual database reader. The HTML contains the app and local input bytes;
    only Pyodide and its packages are downloaded at runtime. ``minimal=True``
    shows only the molecule; ``command_line=True`` keeps command entry in a
    minimal view. Demo material is opt-in via ``include_demos=True``. By
    default, outputs in one notebook page share Pyodide's startup while keeping
    independent engine state; ``shared_runtime=False`` opts out.
    """

    def __init__(
        self,
        path: str | pathlib.Path | None = None,
        *,
        commands: str | Iterable[str] = (),
        width: int | str = "100%",
        height: int = 600,
        pyodide_url: str | None = None,
        minimal: bool = False,
        command_line: bool | None = None,
        include_demos: bool = False,
        shared_runtime: bool = True,
    ) -> None:
        for option, value in (("minimal", minimal), ("command_line", command_line),
                              ("include_demos", include_demos), ("shared_runtime", shared_runtime)):
            if not isinstance(value, bool) and not (option == "command_line" and value is None):
                raise TypeError(f"{option} must be a boolean")
        self.minimal = minimal
        self.command_line = command_line
        self.include_demos = include_demos
        self.shared_runtime = shared_runtime
        length = re.fullmatch(r"(\d+(?:\.\d+)?)(?:%|px|em|rem|vw)", width) if isinstance(width, str) else None
        if isinstance(width, int) and not isinstance(width, bool) and width > 0:
            self.width = f"{width}px"
        elif isinstance(width, str) and length is not None and float(length.group(1)) > 0:
            self.width = width
        else:
            raise ValueError("width must be positive pixels or a CSS length, e.g. '100%'")
        if isinstance(height, bool) or not isinstance(height, int) or height <= 0:
            raise ValueError("height must be a positive integer in pixels")
        self.height = height
        if pyodide_url is not None:
            url = urlsplit(pyodide_url)
            if url.scheme not in {"http", "https"} or not url.netloc:
                raise ValueError("pyodide_url must be an absolute HTTP(S) URL")
        self.pyodide_url = pyodide_url
        self._actions: list[dict[str, str]] = []
        self._files: dict[str, bytes] = {}
        self._document: str | None = None
        self._document_options: tuple[object, ...] | None = None
        if path is not None:
            self.load(path)
        for line in [commands] if isinstance(commands, str) else commands:
            self.do(line)

    def load(
        self,
        path: str | pathlib.Path | None = None,
        *,
        data: str | bytes | None = None,
        format: str = "pdb",
        name: str = "",
    ) -> NotebookViewer:
        """Queue a local file, or text/binary data with its file-format suffix.

        Bytes are captured immediately, so the browser never needs access to
        the kernel's filesystem. ``format='cif'`` or ``'mrc'`` uses the normal
        format registry, including plugin formats present in the bundle.
        """
        if (path is None) == (data is None):
            raise ValueError("provide exactly one of path or data")
        if path is not None:
            source = pathlib.Path(path).expanduser()
            filename, contents = source.name, source.read_bytes()
        else:
            suffix = format.lstrip(".")
            if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", suffix):
                raise ValueError("format must be a file suffix, e.g. 'pdb' or 'cif'")
            if not isinstance(data, (str, bytes)):
                raise TypeError("data must be str or bytes")
            filename = f"structure.{suffix}"
            contents = data.encode("utf-8") if isinstance(data, str) else data
        relative = f"files/{len(self._files)}/{filename}"
        self._files[f"{_ARCHIVE_ROOT}/{relative}"] = contents
        self._actions.append({"kind": "load", "path": relative, "name": str(name)})
        self._document = None
        return self

    def fetch(self, code: str, *, name: str = "", type: str = "") -> NotebookViewer:
        """Queue a PDB/EMDB/AlphaFold/... fetch through Chimol's command API."""
        if not isinstance(code, str) or not code.strip():
            raise ValueError("code must be a nonempty database identifier")
        self._actions.append({"kind": "fetch", "code": code, "name": str(name),
                              "type": str(type)})
        self._document = None
        return self

    def do(self, commands: str) -> NotebookViewer:
        """Queue normal Chimol commands, in order, for the next display.

        Multiline scripts and semicolon-separated commands use the existing
        interpreter. Commands can also be typed in the embedded viewer.
        """
        if not isinstance(commands, str):
            raise TypeError("commands must be a string")
        self._actions.extend({"kind": "command", "line": line}
                             for line in commands.splitlines())
        self._document = None
        return self

    def to_html(self) -> str:
        """Build a complete HTML document, also usable outside a notebook.

        Servable on HTTPS or localhost, with no companion assets. Each first
        build packs the current Python sources rather than reusing a stale
        browser zip. Subsequent calls reuse this object's unchanged snapshot.
        """
        options_key = (self.pyodide_url, self.minimal, self.command_line, self.include_demos, self.shared_runtime)
        if self._document is not None and self._document_options == options_key:
            return self._document
        from emtk.web.serve import WEB_DIR, pack_zip, render_index

        from ..web.serve import bundle

        build = bundle()
        build.app = "chimol.hosts.notebook.page:make_app"
        build.title = "Chimol notebook viewer"
        build.mount = False
        if not self.include_demos:
            # Notebook inputs replace the bundled demos. Keep the ordinary
            # browser bundle intact, including its full demo/tour regression.
            build.exclude = (*build.exclude, "chimol/data/demos/", "chimol/plugins/demos/tours/")
        build.extra_files.update(self._files)
        build.extra_files[f"{_ARCHIVE_ROOT}/startup.json"] = json.dumps(
            {"actions": self._actions, "minimal": self.minimal,
             "command_line": not self.minimal if self.command_line is None else self.command_line,
             "include_demos": self.include_demos},
            ensure_ascii=True,
        ).encode("utf-8")
        if self.pyodide_url is not None:
            build.pyodide_url = self.pyodide_url
        with tempfile.TemporaryDirectory(prefix="chimol-notebook-") as directory:
            archive = pack_zip(build, pathlib.Path(directory) / "app.zip").read_bytes()
        # Input bytes/options must not change the interpreter's compatibility
        # key. Source/data checksums do, so edited code never reuses old imports.
        with zipfile.ZipFile(io.BytesIO(archive)) as packed:
            signature = [(entry.filename, entry.CRC, entry.file_size) for entry in packed.infolist()
                         if not entry.filename.startswith((f"{_ARCHIVE_ROOT}/files/", "chimol/data/demos/",
                                                           "chimol/plugins/demos/tours/"))
                         and entry.filename != f"{_ARCHIVE_ROOT}/startup.json"]
        runtime_key = hashlib.sha256(json.dumps(signature).encode()).hexdigest()[:20]
        boot = (WEB_DIR / "boot.js").read_text(encoding="utf-8")
        config = {
            "app": build.app, "name": build.name,
            "archive": "data:application/zip;base64," + base64.b64encode(archive).decode("ascii"),
            "extract_dir": "/emtk_app", "pyodide_packages": build.pyodide_packages,
            "wheels": [], "mount": False, "drop": True,
            "ready_message": "starting notebook viewer…",
            "minimal": self.minimal,
            "shared_runtime": self.shared_runtime and "globalThis.emtkRuntime" in boot,
            "runtime_key": runtime_key,
            "pyodide_url": build.pyodide_url,
        }
        document = render_index(build, config, build.pyodide_url).replace(
            '<canvas id="view">', '<canvas id="view" tabindex="0">'
        )
        document = document.replace("</style>", "  html, body { background: #fff; color: #333; }\n</style>")
        if self.minimal:
            document = document.replace("</style>", """
  #view { height: 100vh; }
  #bar { position: absolute; bottom: 0; left: 0; right: 0; background: #fff; }
  #files { display: none; }
  body.chimol-ready #bar { display: none; }
</style>""")
        initialize = pathlib.Path(__file__).with_name("initialize.js").read_text(encoding="utf-8")
        archive_loader = pathlib.Path(__file__).with_name("archive.js").read_text(encoding="utf-8")
        shared = pathlib.Path(__file__).with_name("shared.js").read_text(encoding="utf-8")
        scripts = re.sub(r"</script", r"<\\/script", archive_loader + "\n" + shared + "\n" + boot + "\n" + initialize,
                         flags=re.IGNORECASE)
        self._document = document.replace('<script src="boot.js"></script>',
                                          f"<script>\n{scripts}\n</script>")
        self._document_options = options_key
        return self._document

    def save_html(self, path: str | pathlib.Path) -> pathlib.Path:
        """Save the portable document; serve it on HTTPS or localhost."""
        destination = pathlib.Path(path)
        destination.write_text(self.to_html(), encoding="utf-8")
        return destination

    def _repr_html_(self) -> str:
        document = html.escape(self.to_html(), quote=True)
        frame = (
            '<iframe title="Chimol molecular viewer" '
            f'style="width:{self.width};height:{self.height}px;border:0" '
            'allow="fullscreen; clipboard-read; clipboard-write" allowfullscreen '
            f'srcdoc="{document}"></iframe>'
        )
        if self.minimal:
            return frame
        return frame + (
            '<p style="font-size:12px">Chimol needs a WebGPU browser and a trusted notebook '
            'on HTTPS or localhost. If the viewer is missing, rerun this cell or trust the notebook.</p>'
        )

    def display(self) -> None:
        """Display in IPython/Jupyter; IPython is imported only on this call."""
        from IPython.display import display

        display(self)

    def __repr__(self) -> str:
        return f"NotebookViewer({len(self._actions)} startup actions, height={self.height})"
