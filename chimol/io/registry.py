"""``FormatRegistry`` and ``FetchRegistry``: file formats and fetch sources, as data.

Which reader opens a file was a chain of ``endswith`` tests in three places
(``io/structure.py``, the ``load`` command, the host's drop handler); which
database ``fetch`` asks was a dict on the command class. Both are registries
now, and both take entries from plugins:

* :class:`FormatSpec` -- suffixes (longest wins), a *kind* (``structure``,
  ``map``, ``trajectory``, ``session``, ``plan``) that ``load`` routes on, and
  for a plugin structure format a ``read(path) -> StructurePayload`` the
  viewer's ``apply_payload`` understands. The built-in formats register with
  ``read=None`` (the existing readers stay where they are; the registry only
  *names* them), so a plugin can claim a new suffix or, with a higher
  ``priority``, take over an old one.
* :class:`FetchSource` -- how an identifier becomes a URL and a filename.
  Same shape as the ``REPOSITORIES`` table ``fetch`` always had; a plugin's
  source is consulted **before** the built-ins, whose PDB entry is a catch-all.

Owner tags follow the command registry's rule; ``unregister_owner`` takes a
plugin's entries out again.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

#: ``container``: a `.chm.pto` gigastructure the camera flies through rather
#: than a structure the viewer holds -- see ``render/chm.py``.
KINDS = ("structure", "map", "trajectory", "session", "plan", "container",
         "volume", "annotation", "any")


@dataclass(frozen=True)
class FormatSpec:
    name: str
    suffixes: tuple[str, ...]
    kind: str = "structure"
    #: ``read(path)`` when the format owns its reader: a structure kind
    #: returns a :class:`~chimol.io.structure.StructurePayload`, a map kind
    #: a grid (``MrcGrid``, ``NrrdGrid``, ...) the viewer's ``add_volume``
    #: takes. ``None`` means the built-in reader for that kind handles it.
    #: Every kind may carry one -- the registry is the path, so a plugin
    #: can claim a suffix and core finds it (``read_map_grid``).
    read: Optional[Callable[[Path], Any]] = None
    #: ``sniff(path) -> bool`` to confirm a match by content (a shared suffix).
    sniff: Optional[Callable[[Path], bool]] = None
    priority: int = 0
    doc: str = ""


class FormatRegistry:
    def __init__(self) -> None:
        self._specs: list[tuple[FormatSpec, str]] = []

    def register(self, spec: FormatSpec, *, owner: str = "core") -> None:
        if spec.kind not in KINDS:
            raise ValueError(f"unknown format kind {spec.kind!r}; one of {KINDS}")
        self._specs.append((spec, owner))

    def unregister_owner(self, owner: str) -> None:
        self._specs = [(s, o) for s, o in self._specs if o != owner]

    def specs(self) -> list[FormatSpec]:
        return [s for s, _ in self._specs]

    def match(self, path) -> Optional[FormatSpec]:
        """The format that claims *path*: longest suffix, then priority, then a sniff."""
        name = str(Path(str(path)).name).lower()
        best: Optional[FormatSpec] = None
        best_key = (-1, -10**9)
        for spec, _owner in self._specs:
            for suffix in spec.suffixes:
                if name.endswith(suffix.lower()):
                    key = (len(suffix), spec.priority)
                    if key > best_key:
                        if spec.sniff is not None:
                            try:
                                if not spec.sniff(Path(str(path))):
                                    continue
                            except Exception:  # noqa: BLE001 - a sniff that fails does not match
                                continue
                        best, best_key = spec, key
        return best

    def kind_of(self, path) -> Optional[str]:
        spec = self.match(path)
        return None if spec is None else spec.kind

    def suffixes(self, kind: Optional[str] = None) -> tuple[str, ...]:
        """Every suffix registered (for *kind*), longest first -- what a file dialog filters on."""
        out = {sfx for s, _ in self._specs if kind is None or s.kind == kind for sfx in s.suffixes}
        return tuple(sorted(out, key=lambda x: (-len(x), x)))


@dataclass
class FetchSource:
    """One database ``fetch`` can ask.

    ``url`` is a template with ``{id}`` (the normalised identifier) and
    ``{num}`` (its digits); ``resolve(identifier) -> url | None`` may override
    it per entry. ``mirrors`` are templates of other servers with the same file,
    asked in turn when the first cannot be reached. ``pattern`` recognises identifiers that belong here; a
    source with no pattern is only used when named explicitly.
    """

    name: str
    label: str
    url: str
    suffix: str
    normalise: Callable[[str], str] = str.lower
    pattern: Optional[str] = None
    resolve: Optional[Callable[[str], Optional[str]]] = None
    extra: dict = field(default_factory=dict)
    mirrors: tuple[str, ...] = ()


class FetchRegistry:
    def __init__(self) -> None:
        self._sources: list[tuple[FetchSource, str]] = []

    def register(self, source: FetchSource, *, owner: str = "core", first: bool = False) -> None:
        entry = (source, owner)
        if first:
            self._sources.insert(0, entry)
        else:
            self._sources.append(entry)

    def unregister_owner(self, owner: str) -> None:
        self._sources = [(s, o) for s, o in self._sources if o != owner]

    def get(self, name: str) -> Optional[FetchSource]:
        key = (name or "").lower()
        for source, _ in self._sources:
            if source.name.lower() == key:
                return source
        return None

    def names(self) -> list[str]:
        return [s.name for s, _ in self._sources]

    def sources(self) -> list[FetchSource]:
        return [s for s, _ in self._sources]


FORMATS = FormatRegistry()
FETCH = FetchRegistry()


def _grid_reader(module: str, attr: str):
    """A lazy ``path -> grid`` factory; the reader imports on first read.

    The registry is imported by everything, so it must not import the
    readers eagerly (and the browser zip packs them lazily too).
    """
    from importlib import import_module

    def read(path: Path):
        return getattr(import_module(f"chimol.io.{module}"), attr)(path)

    read.__doc__ = f"chimol.io.{module}.{attr}(path)"
    return read


def read_map_grid(path: Path):
    """The grid a map path reads to -- through the registry, or MRC by default.

    A plugin that claims a suffix with a ``read`` takes the file first; the
    built-in MRC family is the fallback that always worked. Every map
    format pushes here, so ``load_map`` and ``convert`` need never import
    a reader by name.
    """
    claimed = FORMATS.match(Path(path))
    if claimed is not None and claimed.read is not None:
        return claimed.read(Path(path))
    from .mrc import load_mrc_grid  # noqa: PLC0415

    return load_mrc_grid(Path(path))


def read_map_source(path: Path):
    """The windowed source a converter walks -- same claim, MrcGrid default.

    ``convert`` must never materialise a giga-map whole (WP3): the claim
    wins when a plugin owns the suffix, else the windowed MRC reader.
    """
    claimed = FORMATS.match(Path(path))
    if claimed is not None and claimed.read is not None:
        return claimed.read(Path(path))
    from .mrc import MrcGrid  # noqa: PLC0415

    return MrcGrid(Path(path))


def _xyz_reader(path):
    from .xyz import read_xyz  # noqa: PLC0415

    return read_xyz(path)


def _register_builtin_formats() -> None:
    from .structure import TRAJECTORY_SUFFIXES  # noqa: PLC0415 - registry imports this module

    F = FormatSpec
    for spec in (
        F("pdb", (".pdb", ".ent", ".pdb.gz"), "structure", doc="Protein Data Bank"),
        F("mmcif", (".cif", ".mmcif", ".bcif", ".cif.gz", ".mmcif.gz"), "structure", doc="mmCIF / BinaryCIF (incl. integrative)"),
        F("xyz", (".xyz",), "structure", read=_xyz_reader, doc="XYZ coordinates (element x y z)"),
        F("ihm-snapshot", (".ihm.npz",), "structure", doc="frozen bead-only PDB-IHM structure"),
        F("rmf", (".rmf", ".rmf3", ".rmf.npz"), "structure", doc="IMP RMF, or its frozen snapshot"),
        F("chm", (".chm.pto",), "container", doc="chunked gigastructure container (PTO)"),
        F("smlm", (".smlm.pto",), "container", doc="SMLM localization container (PTO, gaussian leaves)"),
        F("tomo", (".tomo.pto",), "volume", doc="tiled volume container (PTO, mip levels)"),
        F("dcd", TRAJECTORY_SUFFIXES, "trajectory", doc="coordinate frames onto a loaded topology"),
        F("map", (".map", ".map.gz", ".mrc", ".mrc.gz", ".ccp4", ".ccp4.gz"), "map",
          doc="density map (MRC/CCP4; the built-in kind default)"),
        F("nrrd", (".nrrd", ".nhdr"), "map", read=_grid_reader("nrrd", "NrrdGrid"), doc="NRRD volume"),
        F("tiff", (".tif", ".tiff", ".ome.tiff", ".ome.tif", ".lsm"), "map",
          read=_grid_reader("ome", "read_tiff_volume"), doc="TIFF / OME-TIFF / LSM volume"),
        F("v3draw", (".v3draw", ".raw", ".stack"), "map", read=_grid_reader("v3draw", "V3drawGrid"),
          doc="Vaa3D raw image stack"),
        F("rec", (".rec",), "map", doc="IMOD/tomography plain map"),
        F("session", (".pse", ".cms", ".chimol"), "session", doc="a saved session"),
        F("fps", (".fps.json",), "plan", doc="a labelling plan (dyes, distances)"),
    ):
        FORMATS.register(spec, owner="core")


_register_builtin_formats()

__all__ = ["FETCH", "FORMATS", "FetchRegistry", "FetchSource", "FormatRegistry", "FormatSpec", "KINDS"]


def names_a_session(filename) -> bool:
    """Whether *filename*'s suffix means a session rather than a structure.

    Asked by ``load`` and by ``save`` to route a path, and answered from the
    registry rather than from a tuple of suffixes -- which is what it was, on a
    command group, so a format registered by a plugin could never be a session
    and the two commands that route on it had to reach into a third group to
    ask.
    """
    from pathlib import Path as _Path  # noqa: PLC0415

    return _Path(str(filename)).suffix.lower() in FORMATS.suffixes("session")
