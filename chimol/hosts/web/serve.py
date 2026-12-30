"""chimol's browser build: what goes into the page, served by :mod:`emtk.web`.

The server, the loader (``boot.js``), the page and the DOM event forwarding
are emtk's -- :mod:`emtk.web.serve` builds and serves any emtk app. What is
chimol's is only the **bundle**: which factory to run, which of chimol's files
a page needs, and which dependencies to ship beside it.

Use
---
::

    python -m chimol.hosts.web.serve                  # build and serve
    python -m chimol.hosts.web.serve --build-only     # rebuild the site
    python -m chimol.hosts.web.serve --pyodide DIR --isolate --no-open

which is exactly::

    python -m emtk.web.serve --app chimol.hosts.web.page:make_app \\
        --package chimol --extra-packages ihm --include-suffix .pdb ... \\
        --exclude chimol/hosts/native/ ...

with the version stamp added. Every ``emtk.web.serve`` option works here too
(``--port``, ``--out``, ``--wheels``, ``--pyodide-packages``, ...).
"""
from __future__ import annotations

import pathlib
import re
from collections.abc import Sequence

from emtk.web.serve import INCLUDE_SUFFIXES, Bundle, pack_zip
from emtk.web.serve import main as _emtk_main

__all__ = ["bundle", "pack", "main", "PURE_PYTHON_DEPENDENCIES",
           "MissingDemoData", "registry_demo_files"]

#: chimol's own data file types, on top of emtk's: the demos' material
#: (``data/demos``: the PDBs, the frozen biofilm; the registry's bulk files
#: are added by :func:`registry_demo_files`) is what makes every entry of the Demo menu run in a page that has
#: no checkout to walk to. ``.cif``: the dye library (``plugins/labelling/dyes.cif``).
CHIMOL_SUFFIXES = (".pdb", ".cml", ".dcd", ".npz", ".pto", ".cif")

#: Not shipped to a browser, by archive-path prefix: the desktop host
#: (rendercanvas) -- a page has none -- and the mock viewer. Prefixes, not
#: directory names, so a plugin's own ``app`` directory is not caught.
#: ``testing/parity.py`` **is** shipped, deliberately: it holds the parity
#: report the page answers with.
EXCLUDE_PREFIXES = (
    "chimol/hosts/native/",
    "chimol/testing/mock_viewer.py",
)

#: Pure-Python packages chimol imports that Pyodide does not ship, zipped from
#: wherever they are installed here (emtk is always shipped by emtk's build).
#: ``ihm`` reads integrative mmCIF (``fetch PDBDEV_...``); PyPI has it as an
#: sdist only, so ``micropip`` cannot fetch it in the page, and its optional C
#: accelerator is left behind -- it falls back to Python on its own.
PURE_PYTHON_DEPENDENCIES = ("ihm",)

#: What the status bar says once the first frame is on the canvas; the browser
#: tests wait for "drawn".
READY_MESSAGE = "drawn — drag to rotate, wheel to zoom, click the panel"


def _version_stamp() -> bytes:
    """``chimol/_version.py`` for the archive.

    A page unpacks a zip: there is no installed distribution to ask, so without
    this `diagnose` answered "chimol (source checkout)" on every build ever
    served. The version is known here, at pack time, so it is written down.
    """
    import chimol  # noqa: PLC0415

    return (
        '"""Written by `chimol.hosts.web.serve`. Do not edit."""\n'
        f"__version__ = {chimol.__version__!r}\n"
    ).encode()


class MissingDemoData(RuntimeError):
    """A shipped demo names a registry file this machine does not have.

    Raised by the build rather than shipping a page whose demo breaks: the
    page has no download host to fall back to, so a file the
    archive does not carry is a demo that cannot run.
    """


def _demo_scripts() -> list[pathlib.Path]:
    from chimol.plugins.demos.catalog import DEMO_DIR, SCRIPT_SUFFIX  # noqa: PLC0415

    return sorted(pathlib.Path(DEMO_DIR).glob(f"*{SCRIPT_SUFFIX}"))


def registry_demo_files() -> dict[str, pathlib.Path]:
    """Every registry file a shipped demo names, as ``archive path -> local file``.

    ``chimol/data/registry.json`` records the bulk files the repository does
    not carry (``tools/data_registry.py``); on the desktop they arrive on first
    use from ``CHIMOL_DATA_URL``. A page cannot do that -- no sockets, and the
    host sends no CORS header -- so the archive carries them, where
    a checkout that fetched them holds them (``chimol/data/demos/<name>``) and
    where ``catalog.resolve_structure`` looks before it thinks of the network.

    Taken from the checkout when ``tools/data_registry.py --fetch`` put them
    there (the suffix rule then packs them and they are not listed here), else
    from the demo cache the desktop downloads into
    (:func:`chimol.plugins.demos.fetch.cached`). Either copy must match the
    recorded sha256.

    Raises
    ------
    MissingDemoData
        When a named file is in neither place, or its bytes are not the
        recorded ones: the build stops and says how to get it, rather than
        shipping a page whose demo breaks.
    """
    from chimol.plugins.demos import fetch as fetcher  # noqa: PLC0415
    from chimol.plugins.demos.catalog import DEMO_DIR  # noqa: PLC0415

    registry = fetcher.registry()
    stems = {key.rsplit("/", 1)[-1]: key for key in registry}
    named: dict[str, str] = {}
    for script in _demo_scripts():
        words = set(re.split(r"[\s,]+", script.read_text(encoding="utf-8")))
        for stem, key in stems.items():
            if stem in words:
                named.setdefault(key, script.stem)
    out: dict[str, pathlib.Path] = {}
    problems: list[str] = []
    for key, demo in sorted(named.items()):
        stem = key.rsplit("/", 1)[-1]
        want = registry[key]["sha256"]
        in_tree = pathlib.Path(DEMO_DIR) / stem
        if in_tree.is_file() and fetcher._sha256(in_tree) == want:
            continue                      # packed by the suffix rule
        hit = fetcher.cached(stem)
        if hit is not None and fetcher._sha256(hit) == want:
            out[f"chimol/data/demos/{stem}"] = hit
            continue
        where = hit or in_tree
        state = "does not match the registry" if where.is_file() else "is not here"
        problems.append(f"  {key} (demo {demo!r}) {state}: looked in "
                        f"{in_tree.parent} and {fetcher.cache_dir()}")
    if problems:
        raise MissingDemoData(
            "the page would ship demos whose data it does not carry:\n"
            + "\n".join(problems)
            + "\nrun `python tools/data_registry.py --fetch` (or the demo once on "
              "the desktop) and build again")
    return out


def bundle() -> Bundle:
    """chimol's page, as an :class:`emtk.web.serve.Bundle`."""
    package = pathlib.Path(__file__).resolve().parents[2]
    return Bundle(
        app="chimol.hosts.web.page:make_app",
        packages=[package],
        extra_packages=list(PURE_PYTHON_DEPENDENCIES),
        # numpy for the engine's arrays, Pillow for the glyph atlas: the
        # browser's own PNG decoder is async and the engine uploads the atlas
        # from synchronous code.
        pyodide_packages=["numpy", "Pillow"],
        title="ChiMOL in the browser",
        include_suffixes=tuple(INCLUDE_SUFFIXES) + CHIMOL_SUFFIXES,
        exclude=EXCLUDE_PREFIXES,
        extra_files={"chimol/_version.py": _version_stamp(),
                     **{name: path.read_bytes()
                        for name, path in registry_demo_files().items()}},
        ready_message=READY_MESSAGE,
    )


def pack(destination=None) -> pathlib.Path:
    """Write chimol's archive -- the ``app.zip`` a page unpacks -- to *destination*.

    Defaults to where ``python -m chimol.hosts.web.serve`` builds the site
    (:func:`emtk.web.serve.default_out_dir`).
    """
    from emtk.web.serve import ARCHIVE_NAME, default_out_dir  # noqa: PLC0415

    build = bundle()
    if destination is None:
        destination = default_out_dir(build) / ARCHIVE_NAME
    return pack_zip(build, destination)


def main(argv: Sequence[str] | None = None) -> int:
    """``python -m chimol.hosts.web.serve [emtk.web.serve options]``."""
    return _emtk_main(argv, base=bundle())


if __name__ == "__main__":  # pragma: no cover - a dev server
    raise SystemExit(main())
