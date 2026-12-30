"""Which demos ship, where their scripts are, and how they find their files.

A table and three path lookups, and nothing else: the menu bar is generated from
it *at import time*, so it must import no window. A demo is the fastest way to
find out whether a host works at all.
"""
from __future__ import annotations

import logging
import pathlib
import sys

from ...i18n import mark

logger = logging.getLogger(__name__)

__all__ = [
    "DEMOS",
    "LEFT_OUT_NOTE",
    "available_demos",
    "missing_data",
    "set_data_dirs",
    "data_dirs",
    "DEMO_DIR",
    "SCRIPT_SUFFIX",
    "demo_path",
    "read_demo",
    "resolve_structure",
]

#: Where the shipped scripts live.
#: The ``.cml`` scripts and their material: ``chimol/data/demos``, the shipped
#: non-code directory (the plugin is code; what it runs is data).
DEMO_DIR = pathlib.Path(__file__).resolve().parents[2] / "data" / "demos"

#: The script extension. **ChiMOL's own**, deliberately not PyMOL's ``.pml``:
#: the language is close to PyMOL's -- a line-for-line familiar dialect -- but
#: it is not identical (commands PyMOL lacks, spellings PyMOL rejects), and a
#: file that names itself ``.pml`` promises a parser this is not. See the OKF
#: concept for the compatibility contract.
SCRIPT_SUFFIX = ".cml"

#: Search path for the structures a demo names, so the scripts can say
#: ``load 148l.pdb`` rather than carrying an absolute path that only works on one
#: machine. Tried in order.
#: Sample directories the *host* handed us, tried before the walked ones.
#: A standalone chimol has no ChiSurf checkout to walk to, and a host that
#: knows where sample data lives says so rather than chimol guessing -- the
#: same injection shape as ``settings_dir.set_settings_dir``.
_INJECTED_DIRS: list[pathlib.Path] = []


def set_data_dirs(*dirs: pathlib.Path) -> None:
    """Tell the demo scripts where host sample data lives.

    Parameters
    ----------
    *dirs : pathlib.Path
        Directories that may contain the structures demos name. Tried
        innermost-first before any walked directory; a directory that does
        not exist is kept (the lookup simply misses) so a host can inject
        unconditionally.
    """
    _INJECTED_DIRS[:] = [pathlib.Path(d) for d in dirs]


def _data_dirs() -> tuple[pathlib.Path, ...]:
    """Directories a demo's structure may be found in, innermost first.

    Always ends with the demos' **own** data directory, so a demo ships with
    its material the way a test ships with its fixtures. Without that, a demo
    worked only where some host had injected sample-data directories -- and on
    the standalone host `load 148l.pdb` failed, every command after it said
    "nothing is loaded", and the demo's last line surfaced the whole failure
    as ``orient: nothing to orient``.
    """
    # No walked ChiSurf checkout any more: chimol lives in its own repository,
    # ships every *small* file a demo names in `data/demos`, and a host that
    # has more sample data says so through `set_data_dirs`. The demo cache is
    # last and is where the fetched mesoscale models land, so a second run
    # finds them here rather than downloading again.
    dirs = [*_INJECTED_DIRS, pathlib.Path(DEMO_DIR)]
    try:
        from .fetch import cache_dir  # noqa: PLC0415

        dirs.append(cache_dir())
    except Exception:  # noqa: BLE001 - no settings directory is not an error
        pass
    return tuple(dirs)

#: Demo order. The order is a tour: what the viewer looks like, then how to
#: drive it, then what it can do that PyMOL cannot. Only the **order** is
#: curated here; each demo's title and description live in its own script as a
#: ``# title:`` / ``# note:`` header, so a script added to the directory is a
#: demo -- no table to update and then drift from the files it describes. A
#: script not named here appends after the tour, alphabetically.
_ORDER: tuple[str, ...] = (
    "cartoon",
    "selections",
    "representations",
    "lighting",
    "publication",
    "trajectory",
    "measure",
    "labelling",
    "t4l_network",
    "emdb_map",
    "cryoet",
    "npc_smlm",
    "npc_shareloc",
    "npc_integrative",
    "npc_yeast_integrative",
    "biofilm",
    "flagellarmotor",
    "postsynmushroom",
    "postsynstubby",
    "presynapse",
    "sarscov2",
    "hiv",
    "synvesicle",
    "t7phage",
    "t7phageentry",
    "syngap",
    "gigastream",
)


def _demo_header(path: pathlib.Path) -> tuple[str, str]:
    """Read one script's ``# title:`` and ``# note:`` header lines.

    Falls back to the stem and the first prose line, so a script without the
    header still appears in the menu rather than silently shipping
    unreachable -- the header is convention, not a gate.
    """
    title, note = "", ""
    first_prose = ""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return path.stem, ""
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if not stripped.startswith("#"):
            break  # the commands start; the header, if any, is over
        text = stripped.lstrip("#").strip()
        if text.lower().startswith("title:"):
            title = text.partition(":")[2].strip()
        elif text.lower().startswith("note:"):
            note = text.partition(":")[2].strip()
        elif text and not first_prose:
            first_prose = text
    return title or path.stem, note or first_prose


def _scan_demos() -> tuple[tuple[str, str, str], ...]:
    """Build the demo table from the scripts that are actually on disk."""
    found: dict[str, tuple[str, str, str]] = {}
    for path in sorted(DEMO_DIR.glob(f"*{SCRIPT_SUFFIX}")):
        if not path.is_file():
            continue
        title, note = _demo_header(path)
        found[path.stem] = (path.stem, title, note)
    ordered = [key for key in _ORDER if key in found]
    ordered += sorted(set(found) - set(_ORDER))
    return tuple(found[key] for key in ordered)


#: The demo table: ``(key, title, one-line description)``, auto-populated
#: from the ``.cml`` scripts beside this module.
DEMOS: tuple[tuple[str, str, str], ...] = _scan_demos()

#: What stands below the list where some demos are left out.
LEFT_OUT_NOTE = mark("The demos with larger data are in the desktop program.")

#: The commands whose first argument is a file of the demo's own material.
_LOADERS = ("load", "load_traj", "stream", "volume")


def missing_data(key: str) -> str:
    """The file demo *key* needs and a page cannot get, ``""`` when it can run there.

    A desktop downloads or computes what is not here. A page can do neither:
    the hosts of the large models do not let a page of another address read
    them, and the containers built from them need more memory than a page has.
    So in a page a file is there, packed or as a frozen copy, or it is missing.
    """
    from .material import FROZEN_DEMO_DATA  # noqa: PLC0415

    for line in read_demo(key).splitlines():
        verb, _, rest = line.strip().partition(" ")
        name = rest.split(",")[0].strip()
        if verb not in _LOADERS or not name or name in FROZEN_DEMO_DATA:
            continue
        if not any((folder / name).is_file() or (folder / f"{name}.npz").is_file()
                   for folder in _data_dirs()):
            return name
    return ""


def available_demos() -> tuple[tuple[str, str, str], ...]:
    """The demos to offer on this host: all of :data:`DEMOS`, in a page those that can run."""
    if sys.platform != "emscripten":
        return DEMOS
    return tuple(demo for demo in DEMOS if not missing_data(demo[0]))


#: Directories a demo's structure may be found in, innermost first -- public
#: read access to :func:`_data_dirs`, because "we could not find that file"
#: must be able to say *where* it looked.
data_dirs = _data_dirs


def resolve_structure(name: str) -> str:
    """Find a structure a demo script names, or return the name unchanged.

    Scripts say ``load 148l.pdb`` so they read like something a person would
    type; this is what lets that work from any working directory.

    One demo's material does not exist until it is computed -- see
    :mod:`chimol.plugins.demos.material` -- and is generated here, on first use, so the
    script that wants it still just says ``load``.

    Parameters
    ----------
    name : str
        What the script asked for.

    Returns
    -------
    str
        A path that exists, or *name* unchanged.

    Raises
    ------
    chimol.plugins.demos.material.DemoDataUnavailable
        When the file is one ChiMOL generates and generating it failed. Raised
        rather than swallowed: the alternative is a path that is not there, which
        reads as a missing download.
    """
    from .material import generated_demo_path

    from .material import DemoDataUnavailable

    candidate = pathlib.Path(name)
    if candidate.is_absolute() and candidate.exists():
        return str(candidate)
    from .material import GENERATED_DEMO_VALID

    still_good = GENERATED_DEMO_VALID.get(candidate.name)
    for directory in _data_dirs():
        found = directory / candidate.name
        # Generated material that can go stale (a container written by an
        # older format) is not *found* just because it exists: the demo cache
        # is one of these directories, so returning it here skipped the
        # rebuild below -- `stream` announced "Building ..." and then opened
        # the old file and failed ("version 6 != 7").
        if found.exists() and (still_good is None or still_good(found)):
            return str(found)
    try:
        generated = generated_demo_path(candidate.name)
    except DemoDataUnavailable as exc:
        # The simulator is not here. A **frozen** copy of one run may be --
        # `<name>.npz` beside the demo data (see `io/rmf_snapshot.py`) --
        # which is what a page ships, having no simulator and no RMF
        # library. It is the same result written down rather than
        # recomputed; a host that *can* compute it still does, above.
        frozen = _frozen_copy(candidate.name)
        if frozen is not None:
            logger.warning("%s: showing the frozen copy %s, because %s",
                           candidate.name, frozen.name, exc)
            return str(frozen)
        raise
    if generated is not None:
        return str(generated)
    frozen = _frozen_copy(candidate.name)
    if frozen is not None:
        return str(frozen)

    # **The mesoscale sources are fetched, not shipped.** They are PetWorld's
    # whole-cell models -- twenty megabytes to half a gigabyte each, 1.6 GB for
    # the set -- so they live in the demo cache and arrive on first use. See
    # `fetch`: cached copies are returned without touching the network, and a
    # download that is interrupted leaves something to continue from rather
    # than a file that looks finished.
    from .fetch import fetch  # noqa: PLC0415

    fetched = fetch(candidate.name)
    if fetched is not None:
        return str(fetched)

    return name


def _frozen_copy(name: str) -> pathlib.Path | None:
    """A shipped frozen copy of generated demo material, if any.

    Either a ``<name>.npz`` snapshot beside the demo data (the biofilm), or a
    member of a shipped archive that :data:`material.FROZEN_DEMO_DATA` thaws
    into the demo cache as the ordinary file (the NPC maps and scaffold).
    """
    for directory in _data_dirs():
        found = directory / f"{name}.npz"
        if found.is_file():
            return found
    from .material import FROZEN_DEMO_DATA  # noqa: PLC0415

    thaw = FROZEN_DEMO_DATA.get(name)
    return thaw(name) if thaw is not None else None


def demo_path(key: str) -> pathlib.Path:
    """Path of a shipped demo script.

    Parameters
    ----------
    key : str
        The demo's key, as it appears in :data:`DEMOS`.

    Returns
    -------
    pathlib.Path
    """
    return DEMO_DIR / f"{key}{SCRIPT_SUFFIX}"


def read_demo(key: str) -> str:
    """The text of a shipped demo, or an empty string when it is missing.

    Parameters
    ----------
    key : str

    Returns
    -------
    str
    """
    path = demo_path(key)
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return ""
