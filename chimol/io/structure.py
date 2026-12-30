from __future__ import annotations

import gzip
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Optional, Sequence

import numpy as np

from ..analysis.atom_classes import ATOMIC_NUMBER
from ..analysis.elements import radius_of
from .atoms import ATOM_DTYPE, BEAD_RES_NAME, atom_row, make_bead_rows

if TYPE_CHECKING:  # pragma: no cover
    from ..core.model.hierarchy import HierarchyNode

logger = logging.getLogger(__name__)

StructureFactory = Optional[Callable[[str], object]]

#: The reader that builds a full ``Structure`` (residues, sequence, radius of
#: gyration) from a path, injected by the embedder -- ChiSurf passes its own --
#: so chimol names nobody. A *host* loads with it (``ViewerHost``); a bare
#: :func:`load_structure_payload` call keeps meaning "the built-in parsers",
#: which is what a scene test or the browser asks for. ``None``: none injected.
_STRUCTURE_FACTORY: StructureFactory = None


def set_structure_factory(factory: StructureFactory) -> None:
    """Install the reader a host loads structure files with.

    Parameters
    ----------
    factory : callable or None
        Builds a ``Structure`` from a path; ``None`` removes it.
    """
    global _STRUCTURE_FACTORY
    _STRUCTURE_FACTORY = factory


def structure_factory() -> StructureFactory:
    """Return the injected structure reader, or ``None``.

    Returns
    -------
    callable or None
    """
    return _STRUCTURE_FACTORY


FileDialogCallable = Optional[Callable[..., Sequence[str]]]

_DEFAULT_FILTER = (
    "Structure files (*.pdb *.ent *.cif *.mmcif *.ihm.npz *.dcd);;All files (*.*)"
)

#: The trajectory formats ChiSurf carries a codec for.
#:
#: One constant because two call sites need it and they drifted apart the last
#: time they were written out separately: `load_trajectory_frames` was moved on
#: to DCD while the caller that decides whether to *skip the structure
#: reader* went on naming the old library's formats, so it suppressed the
#: reader's warning for three formats that can no longer be opened and raised
#: it for the two that now can.
TRAJECTORY_SUFFIXES: tuple[str, ...] = (".dcd",)


class TrajectoryFormatError(RuntimeError):
    """Raised when a file is asked of the trajectory loader that it cannot read.

    Distinct from a *failed* read: the format itself is not one ChiSurf carries
    a codec for. The caller must surface this rather than falling back to the
    structure readers, which cannot read it either and would report their own
    error about a file they were never the right reader for.
    """

    pass


def open_structure_files(
    parent: Optional[Any] = None,
    *,
    opener: FileDialogCallable = None,
    description: str = "Open structure file",
    file_type: str = _DEFAULT_FILTER,
) -> list[str]:
    """Ask the caller's *opener* for structure files to load.

    Parameters
    ----------
    parent : object, optional
        Passed through to *opener*; a parent window where the host has one.
    opener : callable, optional
        ``opener(description=..., file_type=...) -> sequence of str``. The only
        way this function reaches a file chooser.
    description, file_type : str, optional
        Title and filter for the chooser.

    Returns
    -------
    list of str
        Chosen paths, or an empty list when there is no opener or the user
        cancelled.

    Notes
    -----
    There is deliberately **no built-in dialog**: the job of this module is
    parsing PDB and mmCIF. A chooser belongs to whichever host is asking, and
    every caller passes one.
    """
    if opener is None:
        return []
    try:
        result = opener(description=description, file_type=file_type)
    except Exception:  # noqa: BLE001 - a cancelled or failed chooser is no files
        return []
    return [str(f) for f in (result or ())]


@dataclass
class StructurePayload:
    """Everything a reader recovered from a file, in one shape.

    Named for what it is rather than for the first reader that produced one: it
    began as a PDB fallback, then carried integrative-mmCIF hierarchies and
    beads, and now carries RMF trajectories too. While it was still called
    ``PdbBackbone`` the RMF reader had its own private route into the viewer,
    and everything the bead path learned -- real radii, sphere impostors,
    hierarchy visibility -- silently did not apply to it.

    Carrying the backbone metadata matters for more than the info panel:
    without residue and chain ids the viewer cannot find segment boundaries and
    splines a single polyline through every atom in file order.

    Attributes
    ----------
    coords : numpy.ndarray
        All coordinates, shape ``(N, 3)``. For a trajectory, the first frame.
    trace_coords : numpy.ndarray or None
        The CA trace, shape ``(M, 3)``, or ``None`` when the file has no
        recognisable protein backbone.
    res_ids, res_names, chain_ids : numpy.ndarray or None
        Per-CA residue number, residue name and chain id, each of length ``M``.
    atoms : numpy.ndarray or None
        Structured per-atom array with ``atom_name``, ``xyz``, ``res_id``,
        ``chain``, ``res_name`` and ``element``. This is what lets the fallback
        draw a *real* cartoon: secondary structure needs N/CA/C/O to assign
        H/E/C, and the ribbon needs the carbonyl to know which way is up.
        Without it the viewer can only spline a thin tube through the CA
        positions, which is the bare-spring look that says "the reader gave up".
    atom_radii : numpy.ndarray or None
        Per-row radii, in the same units as ``coords``. An integrative model's
        beads differ in size by an order of magnitude and the sizes *are* the
        shape of the thing.
    bonds : numpy.ndarray or None
        ``(K, 2)`` explicit connectivity, for a format that states it. Distinct
        from "no bonds": a bead model has none inferred, but an RMF may name
        them.
    frames : numpy.ndarray or None
        ``(T, N, 3)`` trajectory, when the file holds one.
    resolutions : numpy.ndarray or None
        Per row, the resolution of the representation it belongs to, for a file
        that states more than one. ``None`` means the file offers a single
        representation and there is nothing to choose between.
    resolution_default_mask : numpy.ndarray or None
        Per row, whether it belongs to the representation that lives in the
        file's own tree -- the one shown when the file opens.
    hierarchy : HierarchyNode or None
        The tree the file describes -- molecules, and the copies of them this
        model places -- when the format carries one. An integrative mmCIF and an
        RMF both do; a PDB file does not, beyond its chains.
    extras : dict
        Format-specific matter with no place in the common shape: an RMF's
        restraints, provenance and per-frame statistics. Kept opaque here so
        that adding one does not widen this class for every other reader.
    reader : str
        Which reader produced this. ``"mmcif"`` and ``"rmf"`` mean a dedicated
        reader read the file *on purpose* -- that is not a fallback and must not
        be reported as one. ``"pdb"`` means the built-in PDB parser stood in for
        a core reader that was missing or failed, which is worth telling the
        user about.
    """

    coords: np.ndarray
    trace_coords: np.ndarray | None = None
    res_ids: np.ndarray | None = None
    res_names: np.ndarray | None = None
    chain_ids: np.ndarray | None = None
    atoms: np.ndarray | None = None
    atom_radii: np.ndarray | None = None
    bonds: np.ndarray | None = None
    frames: np.ndarray | None = None
    resolutions: np.ndarray | None = None
    resolution_default_mask: np.ndarray | None = None
    reader: str = "pdb"
    hierarchy: object | None = None
    extras: dict = field(default_factory=dict)


def _element_symbol_from_pdb_line(line: str) -> str:
    """Return the element symbol of a PDB ATOM/HETATM record.

    Columns 77-78 carry the element in a modern PDB and are used verbatim when
    present. Older files leave them empty, and then the element has to come from
    the atom-name field -- where it is *right-justified in columns 13-14*. A
    blank or numeric column 13 therefore means a one-letter element, so ``" CA "``
    is an alpha carbon while ``"CA  "`` is calcium and ``"FE  "`` is iron. A
    two-letter reading is additionally rejected when columns 15-16 carry a digit,
    which is how a four-character hydrogen name such as ``"HE21"`` is written --
    helium would otherwise win.

    Parameters
    ----------
    line : str
        PDB ATOM or HETATM record.

    Returns
    -------
    str
        Upper-case element symbol, or an empty string when the record carries no
        atom name at all.
    """
    symbol = line[76:78].strip().upper()
    if symbol:
        return symbol

    name_field = line[12:16].ljust(4).upper()
    candidate = name_field[:2].strip()
    if (
        len(candidate) == 2
        and candidate in ATOMIC_NUMBER
        and not any(ch.isdigit() for ch in name_field[2:])
    ):
        return candidate
    letters = "".join(ch for ch in name_field if ch.isalpha())
    if letters[:1] not in ATOMIC_NUMBER and letters[:2] in ATOMIC_NUMBER:
        # Left-padding a two-letter element (" ZN ") breaks the column rule, but
        # here the strict reading is not an element at all, so take the pair.
        return letters[:2]
    return letters[:1]


def _mmcif_hierarchy(system, row_asym: list) -> "HierarchyNode | None":
    """Build the tree an integrative mmCIF describes, from the rows just read.

    The vocabularies line up with IMP's, which is what the hierarchy panel was
    written against: an ``entity`` is the **molecule** (``Nup84``), a
    ``struct_asym`` is the **copy** of it that appears in this assembly (chain
    ``A``), and each row of the coordinate array belongs to exactly one of
    those copies. The eight-spoke nuclear pore is 31 molecules in 544 copies, so
    the tree is small and the picture it gives -- which nucleoporin is which,
    and how many of each -- is the thing the flat bead cloud cannot show.

    The tree stops at the copy rather than descending to one node per bead: a
    node per bead would be 234,184 of them, and a list that long is not a
    hierarchy anyone reads. The copy carries the row indices of all its beads,
    which is what a click on it needs.

    Parameters
    ----------
    system : ihm.System
        The system just read.
    row_asym : list
        The asym unit each coordinate row came from, in row order.

    Returns
    -------
    HierarchyNode or None
        The root, or ``None`` when the file describes no asym units.
    """
    from ..core.model.hierarchy import HierarchyNode

    if not row_asym:
        return None

    rows_by_asym: dict[int, list[int]] = {}
    for index, asym in enumerate(row_asym):
        rows_by_asym.setdefault(id(asym), []).append(index)

    title = str(getattr(system, "title", "") or "")
    entry_id = str(getattr(system, "id", "") or "structure")
    root = HierarchyNode(
        name=f"{entry_id} - {title}" if title else entry_id,
        node_type="ROOT",
        atom_indices=list(range(len(row_asym))),
    )

    # Group the copies under the molecule they are copies *of*, in first-seen
    # order, so the tree reads in the order the file lists things.
    by_entity: dict[int, HierarchyNode] = {}
    for asym in getattr(system, "asym_units", []) or []:
        rows = rows_by_asym.get(id(asym))
        if not rows:
            continue  # a chain this model does not place
        entity = getattr(asym, "entity", None)
        key = id(entity) if entity is not None else 0
        molecule = by_entity.get(key)
        if molecule is None:
            label = str(
                getattr(entity, "description", None)
                or getattr(entity, "id", None)
                or "unnamed"
            )
            molecule = root.add_child(
                HierarchyNode(name=label, node_type="MOLECULE")
            )
            by_entity[key] = molecule
        chain_id = str(getattr(asym, "id", "") or "?")
        details = str(getattr(asym, "details", "") or "")
        molecule.add_child(
            HierarchyNode(
                name=f"{chain_id} ({details})" if details else chain_id,
                node_type="CHAIN",
                chain_id=chain_id,
                copy_index=len(molecule.children),
                atom_indices=rows,
            )
        )
        molecule.atom_indices.extend(rows)

    if not root.children:
        return None
    return root


def _parse_ihm_spheres_fast(path) -> StructurePayload:
    """Read a bead-only PDB-IHM mmCIF without its full Python object graph.

    Pyodide lacks python-ihm's C tokenizer. On the 29,273-bead NPC spoke the
    pure-Python reader tokenizes 1.4 million values on the browser main thread
    and Chrome marks the page hung. The coordinates we need are one regular
    ``_ihm_sphere_obj_site`` loop; the two small entity/asym loops preserve the
    hierarchy panel. Hybrid atom/sphere files still use the full reader.
    """
    import shlex  # noqa: PLC0415

    from ..core.model.hierarchy import HierarchyNode  # noqa: PLC0415

    source = Path(path)
    opener = gzip.open if str(source).lower().endswith(".gz") else open
    entities: dict[str, str] = {}
    asym_units: dict[str, tuple[str, str]] = {}
    xyz_rows: list[tuple[float, float, float]] = []
    radii: list[float] = []
    chains: list[str] = []
    residue_ids: list[int] = []
    sphere_entities: list[str] = []
    first_model: str | None = None
    has_atom_site = False

    with opener(source, "rt", encoding="utf-8", errors="strict") as handle:
        iterator = iter(handle)
        for line in iterator:
            if line.strip() != "loop_":
                continue
            headers: list[str] = []
            first_data = ""
            for candidate in iterator:
                stripped = candidate.strip()
                if stripped.startswith("_"):
                    headers.append(stripped.split()[0])
                    continue
                first_data = stripped
                break
            if not headers:
                continue
            category = headers[0].split(".", 1)[0]
            if category == "_atom_site":
                has_atom_site = True
                continue
            if category not in (
                "_entity", "_struct_asym", "_ihm_sphere_obj_site"
            ):
                continue

            names = [header.split(".", 1)[1] for header in headers]
            columns = {name: index for index, name in enumerate(names)}
            if category == "_entity":
                required = ("id", "pdbx_description")
            elif category == "_struct_asym":
                required = ("id", "entity_id", "details")
            else:
                required = (
                    "entity_id", "seq_id_begin", "asym_id", "Cartn_x",
                    "Cartn_y", "Cartn_z", "object_radius", "model_id",
                )
            if any(name not in columns for name in required):
                if category == "_ihm_sphere_obj_site":
                    raise ValueError("incomplete _ihm_sphere_obj_site loop")
                continue

            row = first_data
            while row and row != "#" and not row.startswith(("loop_", "_")):
                values = (
                    row.split()
                    if category == "_ihm_sphere_obj_site"
                    else shlex.split(row)
                )
                if len(values) < len(headers):
                    if category == "_ihm_sphere_obj_site":
                        raise ValueError("irregular _ihm_sphere_obj_site row")
                elif category == "_entity":
                    entities[values[columns["id"]]] = values[
                        columns["pdbx_description"]
                    ]
                elif category == "_struct_asym":
                    detail = values[columns["details"]]
                    asym_units[values[columns["id"]]] = (
                        values[columns["entity_id"]],
                        "" if detail in (".", "?") else detail,
                    )
                else:
                    model = values[columns["model_id"]]
                    if first_model is None:
                        first_model = model
                    if model == first_model:
                        try:
                            xyz_rows.append(
                                (
                                    float(values[columns["Cartn_x"]]),
                                    float(values[columns["Cartn_y"]]),
                                    float(values[columns["Cartn_z"]]),
                                )
                            )
                            radii.append(float(values[columns["object_radius"]]))
                            chains.append(values[columns["asym_id"]])
                            residue_ids.append(int(values[columns["seq_id_begin"]]))
                            sphere_entities.append(values[columns["entity_id"]])
                        except (TypeError, ValueError) as exc:
                            raise ValueError(
                                "invalid _ihm_sphere_obj_site coordinate"
                            ) from exc
                try:
                    row = next(iterator).strip()
                except StopIteration:
                    break

    if has_atom_site:
        raise ValueError("hybrid atom/sphere IHM requires the full reader")
    if not xyz_rows:
        raise ValueError(f"No IHM sphere coordinates found in {str(source)!r}")

    coords = np.asarray(xyz_rows, dtype=float)
    atom_radii = np.asarray(radii, dtype=float)
    atoms = make_bead_rows(coords, chain_ids=chains, res_ids=residue_ids)
    atoms["i"] = np.arange(len(atoms), dtype=np.int32)
    atoms["atom_id"] = np.arange(1, len(atoms) + 1, dtype=np.int32)
    atoms["radius"] = atom_radii
    atoms["mass"] = 12.0

    rows_by_asym: dict[str, list[int]] = {}
    entity_by_asym: dict[str, str] = {}
    for index, (chain, entity_id) in enumerate(zip(chains, sphere_entities)):
        rows_by_asym.setdefault(chain, []).append(index)
        entity_by_asym.setdefault(chain, entity_id)

    root = HierarchyNode(
        name=source.stem.split(".")[0], node_type="ROOT",
        atom_indices=list(range(len(coords))),
    )
    molecule_nodes: dict[str, HierarchyNode] = {}
    for chain, rows in rows_by_asym.items():
        entity_id, detail = asym_units.get(
            chain, (entity_by_asym.get(chain, ""), "")
        )
        molecule = molecule_nodes.get(entity_id)
        if molecule is None:
            molecule = root.add_child(
                HierarchyNode(
                    name=entities.get(entity_id, entity_id or "unnamed"),
                    node_type="MOLECULE",
                )
            )
            molecule_nodes[entity_id] = molecule
        molecule.add_child(
            HierarchyNode(
                name=f"{chain} ({detail})" if detail else chain,
                node_type="CHAIN", chain_id=chain,
                copy_index=len(molecule.children), atom_indices=rows,
            )
        )
        molecule.atom_indices.extend(rows)

    seen: set[tuple[str, int]] = set()
    trace_indices: list[int] = []
    for index, key in enumerate(zip(chains, residue_ids)):
        if key in seen:
            continue
        seen.add(key)
        trace_indices.append(index)
    trace_index = np.asarray(trace_indices, dtype=np.intp)
    return StructurePayload(
        coords=coords,
        trace_coords=coords[trace_index] if len(trace_index) >= 2 else None,
        res_ids=np.asarray(residue_ids, dtype=int)[trace_index],
        res_names=np.full(len(trace_index), BEAD_RES_NAME, dtype=object),
        chain_ids=np.asarray(chains, dtype=object)[trace_index],
        atoms=atoms,
        atom_radii=atom_radii,
        reader="mmcif_spheres_fast",
        hierarchy=root if root.children else None,
    )

def _stack_atom_rows(atom_rows, bead_chains, bead_res_ids, bead_xyz):
    """Combine per-atom rows with vectorised bead rows into one array.

    Atoms first, then beads -- the order the two loops appended them in, which
    the coordinate, radius and trace lists are all aligned to. Getting it wrong
    would not raise; it would put every bead's colour on some atom.

    Parameters
    ----------
    atom_rows : list of tuple
        Rows already in :data:`ATOM_DTYPE` order, one per real atom.
    bead_chains : list of str
    bead_res_ids : list of int
    bead_xyz : list of tuple of float
        The bead columns, all of the same length.

    Returns
    -------
    numpy.ndarray or None
        A structured array of :data:`ATOM_DTYPE`, or ``None`` when the file had
        neither atoms nor beads.
    """
    parts = []
    if atom_rows:
        parts.append(np.array(atom_rows, dtype=ATOM_DTYPE))
    if bead_xyz:
        parts.append(
            make_bead_rows(
                np.asarray(bead_xyz, dtype=float),
                chain_ids=bead_chains,
                res_ids=bead_res_ids,
            )
        )
    if not parts:
        return None
    return parts[0] if len(parts) == 1 else np.concatenate(parts)


#: Snapshot-cache layout version. Bump when the fields saved below change.
#: Atoms parsed before the accumulators are converted to arrays and dropped.
#: Half a million is ~40 MB of live Python objects at seven fields an atom --
#: small enough to be invisible, large enough that the per-block numpy overhead
#: does not matter.
_FLUSH_ATOMS = 1 << 19

_MMCIF_SNAPSHOT_VERSION = 4


def _stem_of(path) -> str:
    """The file name without suffixes, for snapshot naming and sweeping."""
    from pathlib import Path  # noqa: PLC0415

    return Path(str(path)).stem.split(".")[0]


def _mmcif_snapshot_path(path):
    """Where the parsed snapshot *directory* for *path* lives, or None."""
    try:
        from pathlib import Path  # noqa: PLC0415

        from ..core.settings.dirs import settings_dir  # noqa: PLC0415

        st = Path(path).stat()
        directory = settings_dir(create=True) / "chimol_cif_cache"
        directory.mkdir(parents=True, exist_ok=True)
        return directory / (
            f"{_stem_of(path)}-v{_MMCIF_SNAPSHOT_VERSION}"
            f"-{st.st_size}-{int(st.st_mtime)}"
        )
    except Exception:
        return None


def _sweep_mmcif_snapshots(snapshot, stem: str) -> None:
    """Drop older snapshots of the same file, whatever format they were."""
    from pathlib import Path  # noqa: PLC0415

    try:
        parent = Path(snapshot).parent
        for old in parent.glob(f"{stem}-v*"):
            if Path(old) == Path(snapshot):
                continue
            if old.is_dir():
                for f in old.iterdir():
                    f.unlink(missing_ok=True)
                old.rmdir()
            else:
                old.unlink(missing_ok=True)
    except Exception:
        logger.debug("snapshot sweep failed", exc_info=True)


#: Categories the PetWorld assembly lives in. All three sit ahead of
#: ``_atom_site`` in a YASARA file, so reading them costs the header and not
#: the coordinates.
_ASSEMBLY_CATEGORIES = ("_pdbx_model", "_pdbx_struct_assembly_gen",
                        "_pdbx_struct_oper_list")


def _expand_oper(expression: str) -> list:
    """``'(1-10)'`` -> ``[1..10]``; also ``'(1,4,7)'`` and bare ids.

    mmCIF also allows a *product* of groups -- ``(1-60)(61-88)`` means every
    pairing -- which YASARA does not emit and which this does not build, since
    a wrong expansion would silently draw the wrong scene. Groups are unioned,
    which is right for the single-group form and detectably wrong for the
    other, rather than quietly plausible.
    """
    out: list[int] = []
    groups = re.findall(r"\(([^)]*)\)", expression) or [expression]
    for group in groups:
        for piece in group.split(","):
            piece = piece.strip()
            if not piece:
                continue
            if "-" in piece[1:]:
                first, _, last = piece.partition("-")
                try:
                    out.extend(range(int(first), int(last) + 1))
                except ValueError:
                    continue
            else:
                try:
                    out.append(int(piece))
                except ValueError:
                    continue
    return out


def _is_yasara_file(path) -> bool:
    """Whether the file carries YASARA's producer banner.

    The banner is the honest discriminator for "might have a PetWorld
    assembly": it is in the first few lines of every YASARA mmCIF, coarse or
    all-atom, and nothing else writes it.
    """
    opener = gzip.open if str(path).lower().endswith(".gz") else open
    try:
        with opener(path, "rt", encoding="utf-8", errors="ignore") as handle:
            return any("YASARA" in handle.readline() for _ in range(64))
    except Exception:
        return False


def _read_pet_assembly(path) -> dict:
    """Per-object instance transforms from a YASARA/PetWorld mmCIF.

    Why this exists
    ---------------
    A PetWorld all-atom model stores its scene **once** and repeats it: the
    stubby postsynapse is "2.389 billion atoms instanced from 3.682 million
    unique atoms and 150 objects", and its own header says so. The instances
    are the first ``pdbx_struct_assembly``; a YASARA extension adds
    ``pdbx_struct_assembly_gen.PDB_model_num`` so each operator range can be
    tied to the object it repeats, and ``pdbx_model`` names the objects and
    states how many copies each has.

    Loading the file without this draws one copy of each object -- 3.7 million
    atoms of filament and scattered protein where the model is a dense spine.
    That is what the demo was doing.

    Two things the previous attempt got wrong, both fixed by construction here:

    * It read ``_pdbx_struct_oper_list`` **positionally**, assuming the PDB's
      interleaved layout (``matrix[1][1..3] vector[1] matrix[2][1..3] ...``).
      YASARA writes all nine matrix elements and *then* the three vector
      components, so the translation was being read out of ``matrix[2][1]``.
      Columns are matched by name here, which handles either order.
    * It never read ``_pdbx_struct_assembly_gen`` at all, so even correct
      operators had nothing saying which object they applied to.

    Returns
    -------
    dict
        ``{model_num: (n, 3, 4) float32}``, empty when the file carries no
        assembly (an ordinary mmCIF, or a coarse-grained PetWorld part).
    """
    opener = gzip.open if str(path).lower().endswith(".gz") else open
    names: list[str] = []
    generated: list[tuple[str, int]] = []
    oper_id: list[int] = []
    oper_num: list[float] = []
    columns: list[str] = []
    block = None
    try:
        with opener(path, "rt", encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                text = line.strip()
                if not text:
                    continue
                if text.startswith("_atom_site."):
                    break                      # everything wanted is above this
                if text.startswith("_"):
                    category = text.split(" ", 1)[0].split(".", 1)
                    if len(category) == 2 and category[0] in _ASSEMBLY_CATEGORIES:
                        if block != category[0]:
                            block, columns = category[0], []
                        columns.append(category[1])
                    else:
                        block = None
                    continue
                if text[0] == "#" or text.startswith(("loop_", "data_")):
                    block = None
                    continue
                if block is None:
                    continue
                if block == "_pdbx_struct_oper_list":
                    parts = text.split()
                    if len(parts) >= len(columns):
                        oper_id.append(int(parts[columns.index("id")]))
                        oper_num.append(parts)
                    continue
                parts = re.findall(r"'[^']*'|\"[^\"]*\"|\S+", text)
                if len(parts) < len(columns):
                    continue
                row = dict(zip(columns, parts))
                if block == "_pdbx_model":
                    names.append(row.get("name", "").strip("'\""))
                elif block == "_pdbx_struct_assembly_gen":
                    generated.append((row.get("oper_expression", "").strip("'\""),
                                      int(row.get("PDB_model_num", 0) or 0)))
    except Exception:
        logger.debug("could not read assembly from %s", path, exc_info=True)
        return {}
    if not generated or not oper_id:
        return {}

    # The operator table, by name. `columns` still holds the oper_list's own
    # header because it was the last block read.
    try:
        want = ["matrix[1][1]", "matrix[1][2]", "matrix[1][3]", "vector[1]",
                "matrix[2][1]", "matrix[2][2]", "matrix[2][3]", "vector[2]",
                "matrix[3][1]", "matrix[3][2]", "matrix[3][3]", "vector[3]"]
        picks = [columns.index(field) for field in want]
    except ValueError:
        logger.debug("unfamiliar oper_list columns in %s: %s", path, columns)
        return {}
    matrices = np.array(
        [[float(row[i]) for i in picks] for row in oper_num], dtype=np.float32
    ).reshape(-1, 3, 4)
    by_id = {int(i): matrices[k] for k, i in enumerate(oper_id)}

    out: dict = {}
    for expression, model_num in generated:
        picked = [by_id[i] for i in _expand_oper(expression) if i in by_id]
        if picked:
            out[int(model_num)] = np.stack(picked)
    if names:
        out["_names"] = names
    return out


def _load_mmcif_snapshot(path, snapshot) -> "StructurePayload | None":
    """Rebuild a payload from a parsed snapshot, or None when it cannot.

    The snapshot is a *directory*: ``atoms.npy`` is the uncompressed
    structured atom array, and ``meta.json`` carries the scalar facts the
    parser derived (pet scaling, per-object run bounds). Uncompressed
    ``.npy`` means ``mmap_mode="r"``: opening a gigastructure is a page-table
    touch per field view, not a 100 MB decompression, and the one real copy
    that follows -- the viewer's centre-and-scale transform -- was always
    going to happen.

    The per-object run table in ``meta.json`` (``first``/``count``/
    ``center``/``radius``, one row per ``pdbx_PDB_model_num``) rides on the
    payload's ``extras`` as ``object_bounds``: the hierarchical handle a
    whole-object cull, a residency decision or an LOD swap needs, answered
    from bounds alone -- no coordinates paged to ask it.
    """
    import json  # noqa: PLC0415

    try:
        meta = json.loads((snapshot / "meta.json").read_text(encoding="utf-8"))
        atoms = np.load(snapshot / "atoms.npy", mmap_mode="r")
        n = int(meta["n"])
        if atoms.shape[0] != n:
            return None
        coords = np.ascontiguousarray(atoms["xyz"])
        radii = np.asarray(atoms["radius"])
        payload = StructurePayload(
            coords=coords,
            trace_coords=None,
            res_ids=np.asarray(atoms["res_id"]),
            res_names=np.asarray(atoms["res_name"]),
            chain_ids=np.asarray(atoms["chain"]),
            atoms=atoms,
            atom_radii=radii,
            reader="mmcif_snapshot",
        )
        payload.extras["pet_model"] = bool(meta.get("pet", False))
        payload.extras["object_bounds"] = meta.get("objects", [])
        payload.extras["object_names"] = meta.get("object_names", [])
        if meta.get("instanced"):
            try:
                with np.load(snapshot / "instances.npz") as bundle:
                    payload.extras["object_instances"] = {
                        int(k): bundle[k] for k in bundle.files
                    }
            except Exception:
                logger.debug("instance cache unreadable in %s", snapshot, exc_info=True)
        logger.info("mmcif: using parsed snapshot %s", snapshot.name)
        return payload
    except Exception:
        return None


#: Past this many uncompressed bytes (~750k atoms) an ordinary entry goes to
#: the streaming parser: the full reader's per-atom objects cost seconds and
#: gigabytes there, and a structure that size is drawn as atoms, not a cartoon.
_MMCIF_FAST_BYTES = 60_000_000


def _mmcif_wants_fast_parser(path) -> bool:
    """Whether a large mmCIF goes to :func:`_parse_mmcif_fast` first.

    The fast parser is the gigastructure path: it reads coordinates and the
    assembly operators and nothing else -- no backbone trace, so no cartoon and
    no secondary structure, and no hierarchy. That is the right trade for a
    YASARA/PetWorld scene and for a file too big for the full reader; for an
    ordinary entry like 3J9M (18 MB) it is a downgrade. Size alone used to
    decide (anything over 3 MB), and only a crash in the fast parser on the
    first water or ligand sent such entries to the full reader.
    """
    import gzip  # noqa: PLC0415
    import struct  # noqa: PLC0415

    name = str(path).lower()
    try:
        if name.endswith(".gz"):
            with open(path, "rb") as handle:  # gzip's ISIZE trailer
                handle.seek(-4, 2)
                size = struct.unpack("<I", handle.read(4))[0]
        else:
            size = Path(path).stat().st_size
    except Exception:  # noqa: BLE001
        size = 0
    if size > _MMCIF_FAST_BYTES:
        return True
    try:
        opener = gzip.open if name.endswith(".gz") else open
        with opener(path, "rt", encoding="utf-8", errors="ignore") as head:
            return any("YASARA" in head.readline() for _ in range(64))
    except Exception:  # noqa: BLE001
        return False


def _parse_mmcif_fast(path: str) -> StructurePayload:
    """Fast streaming mmCIF parser for massive gigastructures and PetWorld models.

    Bypasses heavy AST allocations for multi-million atom files, parsing raw
    coordinate tables and assembly transformation matrices directly in seconds.

    The parse is memoised as a compressed ``.npz`` snapshot beside the settings
    dir (keyed by the file's size and mtime): a 100 MB YASARA file costs ~20 s
    of pure-Python line splitting **once**, and every open after that is the
    time it takes NumPy to mmap the arrays back -- the same
    frozen-snapshot-to-avoid-the-slow-path discipline `io/rmf_snapshot.py`
    established for the biofilm demo.
    """
    import gzip

    snapshot = _mmcif_snapshot_path(path)
    if snapshot is not None and (snapshot / "meta.json").is_file():
        hit = _load_mmcif_snapshot(path, snapshot)
        if hit is not None:
            return hit

    is_gz = str(path).lower().endswith(".gz")
    opener = gzip.open if is_gz else open

    atom_cols: dict[str, int] = {}
    in_atom_site = False
    in_oper_list = False

    coords_list: list[list[float]] = []
    atom_names: list[str] = []
    res_names: list[str] = []
    chains: list[str] = []
    res_ids: list[int] = []
    elements: list[str] = []
    bfactors: list[float] = []
    radii: list[float] = []

    # **Flushed in blocks, not accumulated whole.** These lists used to grow to
    # one Python object per atom per field -- seven of them -- so a 3.7 M-atom
    # file held tens of millions of boxed floats and strings before anything
    # became an array, and measured at 2.9 GB and climbing. A 13 M-atom file
    # would be four times that. Converting every half-million atoms and keeping
    # the arrays instead bounds the live set at one block plus the result, and
    # the result is what the data actually weighs.
    #
    # This is why a 122 MB file needed gigabytes to open, and it applies to any
    # few-million-atom mmCIF, not only to the mesoscale ones.
    blocks: dict[str, list] = {
        "xyz": [], "element": [], "name": [], "resname": [],
        "chain": [], "resid": [], "bfactor": [], "radius": [],
    }
    flushed = 0

    def _flush() -> None:
        """Convert the pending lists to arrays and drop the Python objects."""
        nonlocal flushed
        if not coords_list:
            return
        blocks["xyz"].append(np.array(coords_list, dtype=np.float32))
        blocks["element"].append(np.array(elements, dtype="U4"))
        blocks["name"].append(np.array(atom_names, dtype="U6"))
        blocks["resname"].append(np.array(res_names, dtype="U6"))
        blocks["chain"].append(np.array(chains, dtype="U8"))
        blocks["resid"].append(np.array(res_ids, dtype=np.int32))
        blocks["bfactor"].append(np.array(bfactors, dtype=np.float32))
        blocks["radius"].append(np.array(radii, dtype=np.float32))
        flushed += len(coords_list)
        for holder in (coords_list, elements, atom_names, res_names,
                       chains, res_ids, bfactors, radii):
            holder.clear()

    def _total() -> int:
        """Atoms seen so far, across flushed blocks and the pending lists."""
        return flushed + len(coords_list)

    transforms = []
    pet_elements = {"O1", "O2", "O3", "O4", "O5", "O6", "O7", "O8", "O9", "OA", "OB", "OC"}
    is_pet_model = False

    # Per-object run boundaries: YASARA (and any multi-object mmCIF) stores
    # independent objects as increasing ``pdbx_PDB_model_num``. Recording
    # where each run starts gives the snapshot its hierarchical bounds table
    # -- the handle a cull, a residency decision or an LOD swap answers from
    # without paging any coordinates.
    model_runs: list[tuple[int, int]] = []
    model_ids: list[int] = []
    run_start = 0
    current_model = None

    # Per-line work is the whole cost on a multi-million-row file, so the
    # column indices are resolved once (after the `_atom_site.` header block)
    # into plain locals, and the per-element radius comes from a tiny memo
    # rather than `radius_of`'s strip/upper on every atom.
    x_idx = y_idx = z_idx = el_idx = name_idx = comp_idx = asym_idx = seq_idx = b_idx = None
    model_idx = None
    radius_memo: dict[str, float] = {}
    _coords_append = coords_list.append
    _elements_append = elements.append
    _names_append = atom_names.append
    _resnames_append = res_names.append
    _chains_append = chains.append
    _resids_append = res_ids.append
    _bfactors_append = bfactors.append
    _radii_append = radii.append
    _radius_of = radius_of

    with opener(path, "rt", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            s = line.strip()
            if not s:
                continue
            if s.startswith("_atom_site."):
                in_atom_site = True
                col_name = s.split(".")[1].split()[0]
                atom_cols[col_name] = len(atom_cols)
                continue
            if s.startswith("_pdbx_struct_oper_list."):
                in_oper_list = True
                continue
            if in_atom_site:
                if s[0] == "#" or s.startswith("loop_"):
                    if coords_list:
                        in_atom_site = False
                    continue
                if s[0] == "A" or s[0] == "H":
                    parts = s.split()
                    if parts[0] != "ATOM" and parts[0] != "HETATM":
                        continue
                    if x_idx is None:
                        x_idx = atom_cols.get("Cartn_x", 10)
                        y_idx = atom_cols.get("Cartn_y", 11)
                        z_idx = atom_cols.get("Cartn_z", 12)
                        el_idx = atom_cols.get("type_symbol", 2)
                        name_idx = atom_cols.get(
                            "label_atom_id", atom_cols.get("auth_atom_id", 3)
                        )
                        comp_idx = atom_cols.get(
                            "label_comp_id", atom_cols.get("auth_comp_id", 5)
                        )
                        asym_idx = atom_cols.get(
                            "label_asym_id", atom_cols.get("auth_asym_id", 6)
                        )
                        seq_idx = atom_cols.get(
                            "label_seq_id", atom_cols.get("auth_seq_id", 8)
                        )
                        b_idx = atom_cols.get("B_iso_or_equiv", 14)
                        auth_seq_idx = atom_cols.get("auth_seq_id")
                        model_idx = atom_cols.get("pdbx_PDB_model_num")
                    try:
                        if model_idx is not None:
                            m = parts[model_idx]
                            if m != current_model:
                                if current_model is not None:
                                    model_runs.append((run_start, _total()))
                                    model_ids.append(current_model)
                                current_model = m
                                run_start = _total()
                        # Every field is parsed before anything is appended: a
                        # row that fails half-way used to leave the columns one
                        # entry out of step, and the stack at the end raised --
                        # so every large mmCIF with a water or a ligand fell
                        # back to the slow reader after paying for this one.
                        xyz = (
                            float(parts[x_idx]),
                            float(parts[y_idx]),
                            float(parts[z_idx]),
                        )
                        seq = parts[seq_idx]
                        if seq in (".", "?") and auth_seq_idx is not None:
                            # Non-polymer atoms have no label_seq_id; their
                            # residue number lives in auth_seq_id.
                            seq = parts[auth_seq_idx]
                        res_id = int(seq) if seq not in (".", "?") else -1
                        b_value = float(parts[b_idx])
                        el = parts[el_idx]
                        el = el.upper() if not el.isupper() else el
                        if el in pet_elements:
                            is_pet_model = True
                        _coords_append(xyz)
                        _elements_append(el)
                        _names_append(parts[name_idx])
                        _resnames_append(parts[comp_idx])
                        _chains_append(parts[asym_idx])
                        _resids_append(res_id)
                        _bfactors_append(b_value)
                        r = radius_memo.get(el)
                        if r is None:
                            r = radius_memo[el] = _radius_of(el)
                        _radii_append(r)
                        if len(coords_list) >= _FLUSH_ATOMS:
                            _flush()
                    except (IndexError, ValueError):
                        continue
            elif in_oper_list:
                if s[0] == "#" or s.startswith("loop_"):
                    if transforms:
                        in_oper_list = False
                    continue
                parts = s.split()
                if len(parts) >= 10:
                    try:
                        mat_vals = [float(p) for p in parts if '.' in p or p.lstrip('-').isdigit()][-12:]
                        if len(mat_vals) == 12:
                            tf = np.eye(4, dtype=np.float32)
                            tf[0, 0:3] = mat_vals[0:3]
                            tf[0, 3] = mat_vals[3]
                            tf[1, 0:3] = mat_vals[4:7]
                            tf[1, 3] = mat_vals[7]
                            tf[2, 0:3] = mat_vals[8:11]
                            tf[2, 3] = mat_vals[11]
                            transforms.append(tf)
                    except Exception:
                        pass

    _flush()
    if not blocks["xyz"]:
        raise ValueError(f"No valid atom coordinates found in {path!r}")

    def _joined(key: str) -> np.ndarray:
        """One array per field, and the blocks released as they are consumed."""
        parts = blocks[key]
        out = parts[0] if len(parts) == 1 else np.concatenate(parts)
        parts.clear()
        return out

    coord_scale = 10.0 if is_pet_model else 1.0
    coords_arr = _joined("xyz")
    if coord_scale != 1.0:
        coords_arr *= coord_scale               # in place: no second copy
    radii_arr = _joined("radius")

    # Close the last object run (the loop only closes on a *change*), then
    # compute each run's bounds in one vectorised pass per run: the centre is
    # the mean, the radius the farthest atom from it.
    if current_model is not None:
        model_runs.append((run_start, flushed))
        model_ids.append(current_model)
    object_bounds = []
    for run_index, (first, stop) in enumerate(model_runs or [(0, len(coords_list))]):
        block = coords_arr[first:stop]
        if block.shape[0] == 0:
            continue
        centre = block.mean(axis=0)
        radius = float(
            np.sqrt(((block - centre) ** 2).sum(axis=1).max())
        )
        object_bounds.append(
            {
                # The object's own `pdbx_PDB_model_num`, which is the key the
                # assembly's operator ranges are given against -- without it
                # the runs and the instance lists are two orderings nobody has
                # promised to keep in step.
                "model": int(model_ids[run_index]) if run_index < len(model_ids) else run_index + 1,
                "first": int(first),
                "count": int(stop - first),
                "center": [float(centre[0]), float(centre[1]), float(centre[2])],
                "radius": radius,
            }
        )

    n = int(coords_arr.shape[0])
    atom_rows = np.empty(
        n,
        dtype=[
            ("i", "i4"), ("chain", "U8"), ("res_id", "i4"), ("res_name", "U6"),
            ("atom_id", "i4"), ("atom_name", "U6"), ("element", "U4"),
            ("xyz", "f4", (3,)), ("charge", "f4"), ("radius", "f4"),
            ("bfactor", "f4"), ("mass", "f4"),
        ],
    )
    atom_rows["i"] = np.arange(n, dtype=np.int32)
    atom_rows["chain"] = _joined("chain")
    atom_rows["res_id"] = _joined("resid")
    atom_rows["res_name"] = _joined("resname")
    atom_rows["atom_id"] = np.arange(1, n + 1, dtype=np.int32)
    atom_rows["atom_name"] = _joined("name")
    atom_rows["element"] = _joined("element")
    atom_rows["xyz"] = coords_arr
    atom_rows["charge"] = 0.0
    atom_rows["radius"] = radii_arr
    atom_rows["bfactor"] = _joined("bfactor")
    atom_rows["mass"] = 12.0

    payload = StructurePayload(
        coords=coords_arr,
        trace_coords=None,
        res_ids=np.array(res_ids, dtype=int),
        res_names=np.array(res_names, dtype=object),
        chain_ids=np.array(chains, dtype=object),
        atoms=atom_rows,
        atom_radii=radii_arr,
        reader="mmcif_fast",
    )
    payload.extras["pet_model"] = is_pet_model
    payload.extras["object_bounds"] = object_bounds
    # The instance transforms, when the file carries an assembly. Read only
    # for a PetWorld-style file: it is a second pass over the header, and an
    # ordinary mmCIF has nothing there to find.
    # Gated on the **producer**, not on `is_pet_model`. The coarse-grained
    # parts are "pet" models; the all-atom ones are not, and they are exactly
    # the files that carry an assembly -- so keying off the coarse-element
    # sniff read the instances for the models that do not have any and skipped
    # them for the models that do.
    assembly = _read_pet_assembly(path) if _is_yasara_file(path) else {}
    object_names = assembly.pop("_names", [])
    if assembly:
        payload.extras["object_instances"] = assembly
        payload.extras["object_names"] = object_names

    # Write the snapshot best-effort: a cache that cannot be written is a
    # slower first open, never an error. ``atoms.npy`` is saved uncompressed
    # so a warm open mmaps it (no decompression, no object-dtype round trip);
    # ``meta.json`` carries the scalars and the per-object bounds table.
    # Older snapshots of the same file -- a re-download changed its mtime --
    # are swept in whatever format they were, so the cache cannot grow a
    # hundred megabytes per revision.
    if snapshot is not None:
        import json as _json  # noqa: PLC0415

        try:
            snapshot.mkdir(parents=True, exist_ok=True)
            np.save(snapshot / "atoms.npy", atom_rows, allow_pickle=False)
            if assembly:
                # Half a million 3x4 matrices is 25 MB of float32 and would be
                # ten times that as JSON, so it rides beside the atoms rather
                # than inside `meta.json`.
                np.savez(
                    snapshot / "instances.npz",
                    **{str(k): v for k, v in assembly.items()},
                )
            (snapshot / "meta.json").write_text(
                _json.dumps(
                    {
                        "version": _MMCIF_SNAPSHOT_VERSION,
                        "n": n,
                        "pet": is_pet_model,
                        "objects": object_bounds,
                        "object_names": object_names,
                        "instanced": bool(assembly),
                    }
                ), encoding="utf-8"
            )
            _sweep_mmcif_snapshots(snapshot, _stem_of(path))
        except Exception:
            logger.debug("could not write mmcif snapshot %s", snapshot, exc_info=True)
    return payload


def _parse_mmcif_backbone(path: str) -> StructurePayload:
    """Read an mmCIF file with the format's own reference library.

    Handled by ``ihm``, which is written by the people who define the IHM
    dictionary and is what IMP itself uses. That matters more here than it might
    elsewhere: an integrative entry carries its coordinates as **beads** in
    ``_ihm_sphere_obj_site`` rather than atoms, alongside a large and evolving
    set of categories describing how the model was made. A hand-rolled loop
    parser was tried first and was a bad trade -- it read one NPC spoke in 34
    seconds where this takes 0.2, and it silently ignored everything it had not
    been taught.

    Both shapes are read:

    ``atoms``
        Ordinary atomic models, as any PDB mmCIF entry has.
    ``spheres``
        The beads of an integrative model, each standing for a residue range and
        carrying its own radius. The nuclear pore complex is published this way
        -- tens of thousands of spheres and not one atom.
    """
    import ihm.reader

    # BinaryCIF is msgpack, not text. It was routed here along with `.cif` and
    # then opened in **text** mode with `errors="ignore"` -- which cannot work
    # and, worse, cannot fail honestly: the decoder discards every byte it
    # cannot make into UTF-8, so the reader saw a truncated nonsense document
    # and reported "no coordinates" rather than "this is a binary format".
    # `ihm` reads it given a binary handle and `format="BCIF"`.
    binary = str(path).lower().endswith(".bcif")
    is_gz = str(path).lower().endswith(".gz")
    if binary:
        with open(path, "rb") as handle:
            systems = ihm.reader.read(handle, format="BCIF")
    elif is_gz:
        import gzip

        with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as handle:
            systems = ihm.reader.read(handle)
    else:
        with open(path, encoding="utf-8", errors="ignore") as handle:
            systems = ihm.reader.read(handle)
    if not systems:
        raise ValueError(f"No structure found in {path!r}")
    system = systems[0]

    models = [
        model
        for state_group in system.state_groups
        for state in state_group
        for model_group in state
        for model in model_group
    ]
    if not models:
        models = [
            model for group in getattr(system, "orphan_model_groups", []) or []
            for model in group
        ]
    if not models:
        raise ValueError(f"No coordinates found in {path!r}")

    # Detect YASARA PetWorld coarse models (where 1 nm = 1 A coordinate scale)
    pet_elements = {"O1", "O2", "O3", "O4", "O5", "O6", "O7", "O8", "O9", "OA", "OB", "OC"}
    is_pet_model = any(
        str(getattr(a, "type_symbol", "") or a.atom_id[:2] or "").upper() in pet_elements
        for m in models for a in getattr(m, "_atoms", [])[:20]
    )
    coord_scale = 10.0 if is_pet_model else 1.0

    # YASARA files (PetWorld and its all-atom twins) store *independent
    # objects* as increasing pdbx_PDB_model_num entries -- every model is part
    # of one assembly and all must load. Every other multi-model file is an
    # ensemble (NMR states, MD snapshots) whose members would be drawn on top
    # of each other, so only the first loads. The discriminator is the producer
    # banner, sniffed from the file head rather than guessed from the count.
    is_yasara = False
    try:
        import gzip as _gzip  # noqa: PLC0415

        _opener = _gzip.open if str(path).lower().endswith(".gz") else open
        with _opener(path, "rt", encoding="utf-8", errors="ignore") as _head:
            is_yasara = any("YASARA" in _head.readline() for _ in range(64))
    except Exception:
        is_yasara = False

    target_models = models if (is_pet_model or is_yasara) else [models[0]]

    coords: list[tuple[float, float, float]] = []
    atom_rows: list[tuple] = []
    bead_chains: list[str] = []
    bead_res_ids: list[int] = []
    bead_xyz: list[tuple[float, float, float]] = []
    radii: list[float] = []
    trace: list[tuple[float, float, float]] = []
    res_ids: list[int] = []
    res_names: list[str] = []
    chain_ids: list[str] = []
    seen: set[tuple[str, int]] = set()
    row_asym: list[object] = []
    element_radius: dict[str, float] = {}

    # Where each object's atoms start and stop. The same table the fast path
    # builds, for the same reason: an assembly names its operator ranges
    # against `pdbx_PDB_model_num`, so without the runs there is nothing for
    # half a million placements to be placements *of*.
    object_runs: list[tuple[int, int]] = []
    for m_idx, model in enumerate(target_models):
        m_prefix = f"M{m_idx+1}" if len(target_models) > 1 else ""
        run_first = len(coords)
        for atom in model._atoms:
            xyz = (float(atom.x) * coord_scale, float(atom.y) * coord_scale, float(atom.z) * coord_scale)
            base_chain = str(getattr(atom.asym_unit, "id", "") or "")
            chain = f"{base_chain}_{m_prefix}" if (base_chain and m_prefix) else (base_chain or m_prefix)
            row_asym.append(atom.asym_unit)
            try:
                res_id = int(atom.seq_id)
            except (TypeError, ValueError):
                res_id = m_idx + 1 if is_pet_model else -1
            res_name = ""
            try:
                comp = atom.asym_unit.sequence[atom.seq_id - 1]
                res_name = str(getattr(comp, "id", "") or "")
            except Exception:
                pass
            if is_pet_model and not res_name:
                res_name = f"OBJ{m_idx+1}"
            element = str(atom.type_symbol or atom.atom_id[:2] or "C").upper()
            try:
                biso = float(getattr(atom, "biso", None) or 0.0)
            except (TypeError, ValueError):
                biso = 0.0
            coords.append(xyz)
            # The element's own radius, not 0: a coarse 'pet' file is nothing
            # *but* atoms, so a zero radius column meant "no per-atom radii"
            # and the viewer drew every bead at one default size -- the
            # large-balls artefact. Real per-element radii ride through the
            # same `atom_radii` channel the integrative beads use.
            radius = element_radius.get(element)
            if radius is None:
                radius = element_radius[element] = radius_of(element)
            radii.append(radius)
            atom_rows.append(
                atom_row(
                    atom_name=str(atom.atom_id),
                    res_name=res_name,
                    chain=chain,
                    res_id=res_id,
                    element=element,
                    xyz=xyz,
                    bfactor=biso,
                    radius=radius,
                )
            )
            if atom.atom_id != "CA" or getattr(atom, "het", False) or res_id < 0:
                continue
            if (chain, res_id) in seen:
                continue
            seen.add((chain, res_id))
            trace.append(xyz)
            res_ids.append(res_id)
            res_names.append(res_name)
            chain_ids.append(chain)

        for sphere in getattr(model, "_spheres", []):
            xyz = (float(sphere.x) * coord_scale, float(sphere.y) * coord_scale, float(sphere.z) * coord_scale)
            base_chain = str(getattr(sphere.asym_unit, "id", "") or "")
            chain = f"{base_chain}_{m_prefix}" if (base_chain and m_prefix) else (base_chain or m_prefix)
            row_asym.append(sphere.asym_unit)
            try:
                res_id = int(sphere.seq_id_range[0])
            except (TypeError, ValueError, IndexError):
                res_id = len(coords) + 1
            try:
                radius = float(sphere.radius) * coord_scale
            except (TypeError, ValueError):
                radius = 2.0 * coord_scale
            coords.append(xyz)
            radii.append(radius)
            bead_chains.append(chain)
            bead_res_ids.append(res_id)
            bead_xyz.append(xyz)
            if (chain, res_id) in seen:
                continue
            seen.add((chain, res_id))
            trace.append(xyz)
            res_ids.append(res_id)
            res_names.append(BEAD_RES_NAME)
            chain_ids.append(chain)

        object_runs.append((run_first, len(coords)))

    if not coords:
        raise ValueError(f"No coordinates found in {path!r}")

    atoms = _stack_atom_rows(atom_rows, bead_chains, bead_res_ids, bead_xyz)
    if atom_rows and atoms is not None:
        # The loop above traces CA atoms only, so a DNA/RNA chain got no residues:
        # a DNA-only model had no sequence at all and a protein-DNA complex listed
        # only its amino acids. The shared
        # trace picks one atom per nucleotide (P, else a sugar atom) next to CA,
        # as the PDB reader already does; it is used when it covers more residues.
        from ..geometry.trace import _extract_ca_trace  # noqa: PLC0415

        t_coords, t_ids, t_names, t_chains = _extract_ca_trace(atoms)
        if t_coords is not None and t_ids is not None and len(t_coords) > len(trace):
            trace = [tuple(c) for c in np.asarray(t_coords, dtype=float)]
            res_ids = list(np.asarray(t_ids, dtype=int))
            res_names = list(t_names) if t_names is not None else [""] * len(trace)
            chain_ids = list(t_chains) if t_chains is not None else [""] * len(trace)

    has_trace = len(trace) >= 2
    backbone = StructurePayload(
        coords=np.asarray(coords, dtype=float),
        trace_coords=np.asarray(trace, dtype=float) if has_trace else None,
        res_ids=np.asarray(res_ids, dtype=int) if has_trace else None,
        res_names=np.asarray(res_names, dtype=object) if has_trace else None,
        chain_ids=np.asarray(chain_ids, dtype=object) if has_trace else None,
        atoms=atoms,
        reader="mmcif",
        hierarchy=_mmcif_hierarchy(system, row_asym),
    )
    # Published only when the runs account for **every** atom. This reader
    # collects atoms and beads down separate paths, so a per-model run table
    # built from `model._atoms` alone can cover a small fraction of the
    # coordinates -- measured at 165 of 38,176 on a flagellar motor. Instance
    # transforms keyed against runs like that would place a handful of atoms
    # correctly and silently drop the rest, which is worse than not offering
    # the table at all: the caller can fall back, but it cannot detect a lie.
    covered = sum(stop - first for first, stop in object_runs)
    if len(object_runs) > 1 and covered == len(coords):
        span = np.asarray(coords, dtype=float)
        backbone.extras["object_bounds"] = [
            {
                "model": index + 1,
                "first": int(first),
                "count": int(stop - first),
                "center": span[first:stop].mean(axis=0).tolist(),
                "radius": float(
                    np.linalg.norm(span[first:stop] - span[first:stop].mean(axis=0),
                                   axis=1).max()
                ),
            }
            for index, (first, stop) in enumerate(object_runs)
            if stop > first
        ]
    if any(value > 0.0 for value in radii):
        backbone.atom_radii = np.asarray(radii, dtype=float)
    return backbone


def _parse_rmf(path: Path) -> StructurePayload:
    """Read an RMF as the same payload every other reader produces.

    An RMF is a bead model with a trajectory and a hierarchy, which is a
    superset of what an integrative mmCIF holds -- not a different kind of
    thing. Reading it into the same shape is what lets it share the bead
    depiction (real radii, sphere impostors past a budget), the hierarchy
    panel's visibility check boxes, and the selection and measurement commands,
    instead of each having to be taught about RMF separately.

    Parameters
    ----------
    path : pathlib.Path
        The ``.rmf`` / ``.rmf3`` file.

    Returns
    -------
    StructurePayload
        With ``frames`` set, and ``resolutions`` set when the file states more
        than one representation.
    """
    from .rmf_snapshot import SNAPSHOT_SUFFIX, is_snapshot, read_rmf_snapshot

    if is_snapshot(path):
        data = read_rmf_snapshot(path)
    else:
        from .rmf import RMF, load_rmf_full

        snapshot = path.with_name(path.name + SNAPSHOT_SUFFIX[len(".rmf"):])
        if RMF is None and snapshot.is_file():
            # No RMF library on this host (a page has none), but the file was
            # frozen beside itself: read the frozen copy through the same
            # path below, so nothing downstream knows the difference.
            data = read_rmf_snapshot(snapshot)
        else:
            data = load_rmf_full(path)
    frames = np.asarray(data["frames"], dtype=float)

    return StructurePayload(
        coords=frames[0],
        trace_coords=frames[0],
        res_ids=data["res_ids"],
        res_names=data["res_names"],
        chain_ids=data["chain_ids"],
        atoms=data["atoms"],
        atom_radii=np.asarray(data["radii"], dtype=float),
        bonds=data.get("bond_pairs"),
        frames=frames,
        resolutions=data.get("resolutions"),
        resolution_default_mask=data.get("resolution_default_mask"),
        reader="rmf",
        hierarchy=data["hierarchy"],
        extras={
            "restraints": data.get("restraints"),
            "rmf_provenance": data.get("rmf_provenance"),
            "frame_radii": data.get("frame_radii"),
            "frame_colors": data.get("frame_colors"),
            "bead_colors": data.get("colors"),
            "rmf_frame_series": data.get("rmf_frame_series", {}),
            "rmf_frame_metadata": data.get("rmf_frame_metadata", {}),
            "rmf_resolutions": data.get("rmf_resolutions", []),
        },
    )


def _parse_pdb_backbone(path: str) -> StructurePayload:
    """Parse coordinates and the CA backbone out of a PDB file.

    Only the first model is read, and alternate locations other than the first
    are skipped, so that a multi-model or altloc-bearing file does not produce a
    trace that jumps between conformers.

    Parameters
    ----------
    path : str
        Path to the PDB file.

    Returns
    -------
    StructurePayload
        Coordinates and, when a protein backbone is present, the CA trace with
        its residue metadata.

    Raises
    ------
    ValueError
        If the file contains no usable atom coordinates.
    """
    coords: list[tuple[float, float, float]] = []
    trace: list[tuple[float, float, float]] = []
    res_ids: list[int] = []
    res_names: list[str] = []
    chain_ids: list[str] = []
    atom_rows: list[tuple] = []
    seen_residues: set[tuple[str, str]] = set()
    # PRD-128 WP11: ANISOU records, by atom row: U11 U22 U33 U12 U13 U23 (A^2).
    anisou: dict[int, tuple] = {}

    with open(path, encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if line.startswith("ENDMDL"):
                break
            if line.startswith("ANISOU") and atom_rows:
                # It follows its atom; an altloc the atom loop skipped is skipped
                # here too, so the tensor never lands on the wrong row.
                if line[16:17] in (" ", "", "A"):
                    try:
                        anisou[len(atom_rows) - 1] = tuple(
                            int(line[28 + 7 * k:35 + 7 * k]) * 1e-4 for k in range(6))
                    except ValueError:
                        pass
                continue
            is_atom = line.startswith("ATOM")
            if not (is_atom or line.startswith("HETATM")):
                continue
            try:
                xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
            except ValueError:
                continue

            # Alternate locations are dropped here rather than further down, so
            # that ``coords`` and ``atoms`` stay index-aligned: the viewer maps
            # per-atom masks and colours between them by position.
            altloc = line[16:17]
            if altloc not in (" ", "", "A"):
                continue
            coords.append(xyz)

            chain = line[21:22].strip()
            res_name = line[17:20].strip()
            atom_name = line[12:16].strip()
            try:
                res_id = int(line[22:26])
            except ValueError:
                res_id = -1

            # Element from columns 77-78 when present, else from the atom-name
            # columns -- CPK colouring, ``elem`` selections and the metal/solvent
            # classes all read this field at face value.
            element = _element_symbol_from_pdb_line(line)

            # Columns 77-78 carry the B-factor's neighbours; the occupancy and
            # B-factor themselves are read because the canonical row has fields
            # for them and `spectrum b` is the reason anyone wants them.
            try:
                bfactor = float(line[60:66])
            except ValueError:
                bfactor = 0.0

            atom_rows.append(
                atom_row(
                    atom_name=atom_name,
                    res_name=res_name,
                    chain=chain,
                    res_id=res_id,
                    element=element,
                    xyz=xyz,
                    bfactor=bfactor,
                    # By element -- see the mmCIF reader above for why.
                    radius=radius_of(element),
                )
            )

            # The CA trace drives the cartoon/trace geometry, so it must come
            # from polymer records only -- ligands and waters are not backbone.
            if not is_atom:
                continue
            if atom_name != "CA":
                continue
            res_seq = line[22:27].strip()  # includes the insertion code
            key = (chain, res_seq)
            if key in seen_residues:
                continue
            seen_residues.add(key)
            if res_id < 0:
                continue
            trace.append(xyz)
            res_ids.append(res_id)
            res_names.append(res_name)
            chain_ids.append(chain)

    if not coords:
        raise ValueError(f"No atom coordinates found in {path!r}")

    atoms = np.array(atom_rows, dtype=ATOM_DTYPE) if atom_rows else None

    if len(trace) < 2 and atoms is not None:
        # No protein backbone: a nucleic acid's trace (one atom per residue,
        # P or a sugar atom), which this CA-only reader never made -- so DNA
        # opened here got a cartoon threaded through every atom and no bases
        # (found drawing the nucleotide styles of PRD-128 WP11).
        from ..geometry.trace import _extract_ca_trace  # noqa: PLC0415

        t_coords, t_ids, t_names, t_chains = _extract_ca_trace(atoms)
        if t_coords is not None and len(t_coords) >= 2 and t_ids is not None:
            trace = [tuple(c) for c in np.asarray(t_coords, dtype=float)]
            res_ids = list(np.asarray(t_ids, dtype=int))
            res_names = list(t_names) if t_names is not None else [""] * len(trace)
            chain_ids = list(t_chains) if t_chains is not None else [""] * len(trace)

    extras = {}
    if anisou:
        table = np.full((len(atom_rows), 6), np.nan)
        for row, values in anisou.items():
            table[row] = values
        extras["anisou"] = table
    if len(trace) >= 2:
        return StructurePayload(
            coords=np.asarray(coords, dtype=float),
            trace_coords=np.asarray(trace, dtype=float),
            res_ids=np.asarray(res_ids, dtype=int),
            res_names=np.asarray(res_names, dtype=object),
            chain_ids=np.asarray(chain_ids, dtype=object),
            atoms=atoms,
            extras=extras,
        )
    return StructurePayload(coords=np.asarray(coords, dtype=float), atoms=atoms, extras=extras)


def parse_pdb_secondary_structure(path: str | Path) -> dict[tuple[str, int], str] | None:
    """Read the author-deposited ``HELIX``/``SHEET`` records from a PDB file.

    A deposited structure carries the depositor's own secondary-structure
    annotation, and that is what PyMOL shows unless the user explicitly asks it
    to recompute with ``dss``. For 148L the two agree exactly, so honouring the
    records is both closer to PyMOL and closer to the truth than any local
    estimate. Files without the records (predictions, trajectory frames, edited
    structures) simply return ``None`` and the caller falls back to computing.

    Parameters
    ----------
    path : str or pathlib.Path
        PDB file to read. Only the header records are parsed.

    Returns
    -------
    dict or None
        ``{(chain_id, residue_number): "H" | "E"}`` covering every residue the
        records span, or ``None`` when the file declares no secondary structure.

    Notes
    -----
    Column positions follow the PDB format: ``HELIX`` puts the initial chain and
    sequence number at columns 20 and 22-25 and the terminal ones at 32 and
    34-37; ``SHEET`` uses 22 and 23-26, and 33 and 34-37. Records spanning
    different start and end chains are skipped rather than guessed at.
    """
    records: dict[tuple[str, int], str] = {}

    def _span(code: str, chain0: str, res0: str, chain1: str, res1: str) -> None:
        c0, c1 = chain0.strip(), chain1.strip()
        if c0 != c1:
            return
        try:
            lo, hi = int(res0), int(res1)
        except ValueError:
            return
        if hi < lo:
            lo, hi = hi, lo
        for res in range(lo, hi + 1):
            records[(c0, res)] = code

    try:
        with open(path, encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                if line.startswith("HELIX "):
                    _span("H", line[19:20], line[21:25], line[31:32], line[33:37])
                elif line.startswith("SHEET "):
                    _span("E", line[21:22], line[22:26], line[32:33], line[33:37])
                elif line.startswith(("ATOM", "HETATM", "MODEL")):
                    break  # the records all precede the coordinates
    except Exception:
        # Never let a malformed header cost the caller its structure: fall back
        # to computing the assignment, but say so rather than failing silently.
        logger.warning("Could not read secondary-structure records from %s", path,
                       exc_info=True)
        return None

    return records or None


def load_trajectory_cell(path: Path):
    """The per-frame periodic box, when the trajectory carries one.

    Returns
    -------
    tuple of numpy.ndarray, or None
        ``(lengths, angles)`` -- ``(T, 3)`` each, in Angstrom and degrees --
        or ``None`` for a trajectory written without a unit cell.

    Notes
    -----
    :func:`load_trajectory_frames` reads this and throws it away
    (``xyz, _, _ = read_dcd(...)``), which is where chimol's periodic
    boundaries went: the DCD reader parses the cell perfectly well and nothing
    downstream ever saw it. Read separately rather than by widening that
    function's return, because a caller that only wants coordinates should not
    have to know a box exists.
    """
    suffix = path.suffix.lower()
    if suffix not in TRAJECTORY_SUFFIXES:
        return None
    try:
        from .dcd import read_dcd  # noqa: PLC0415

        _xyz, lengths, angles = read_dcd(str(path))
    except Exception:  # noqa: BLE001 - a missing box is not a failed load
        return None
    if lengths is None or np.size(lengths) == 0:
        return None
    lengths = np.asarray(lengths, dtype=float).reshape(-1, 3)
    if angles is None or np.size(angles) == 0:
        angles = np.full_like(lengths, 90.0)
    else:
        angles = np.asarray(angles, dtype=float).reshape(-1, 3)
    return lengths, angles


def load_trajectory_frames(path: Path) -> np.ndarray:
    """Load a trajectory or multi-frame structure through ChiSurf's own codecs.

    The returned array has shape ``(T, N, 3)`` with coordinates in Angstroms.
    This helper is only used for formats that are not handled by the IMP-based
    readers in :mod:`chisurf.core.fio.structure.coordinates`.

    Raises
    ------
    TrajectoryFormatError
        If ``path`` is not one of the trajectory formats ChiSurf reads.
    """

    suffix = path.suffix.lower()
    if suffix not in TRAJECTORY_SUFFIXES:
        raise TrajectoryFormatError(
            f"File type '{suffix}' is not a trajectory ChiSurf reads (.dcd is)"
        )

    # chimol's own reader -- `io/dcd.py`, moved here from ChiSurf on the rule
    # that structure I/O is chimol's.
    # No guard and no fallback: it is part of this package now, so it is
    # either importable or the install is broken.
    from .dcd import read_dcd  # noqa: PLC0415

    xyz, _, _ = read_dcd(str(path))              # already Angstrom; see below
    arr = np.ascontiguousarray(xyz, dtype=float)
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise RuntimeError(f"invalid coordinates in '{path}': shape {arr.shape!r}")
    return arr


#: Van-der-Waals radii, in Angstrom, for the elements a trajectory carries.
_VDW = {"H": 1.20, "C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80}


def load_trajectory_atoms(path: Path, first_frame: np.ndarray):
    """Return ``None``: DCD carries no topology.

    They store coordinates and nothing else, so there are no atom names,
    residues or chains to recover. The caller falls back to a bare point cloud,
    which is what the previous reader produced for these formats too — the
    topology it could read belonged to the HDF5 trajectories ChiSurf no longer
    supports.
    """
    return None

def _read_full_model(structure_factory: Callable[..., object], path: Path) -> object:
    """Build a structure that keeps waters, ligands and modified residues.

    The core reader is tuned for modelling and drops solvent and non-standard
    residues by default, which is wrong for a viewer: a deposited entry then
    appears without the waters and ligands that PyMOL shows, and the atom counts
    disagree with the file. Ask for the full model, and fall back to the plain
    call for factories that predate the arguments (or are not the core reader at
    all, as in standalone Chimol).

    Parameters
    ----------
    structure_factory : callable
        Factory taking a path and returning a structure object.
    path : pathlib.Path
        File to read.

    Returns
    -------
    object
        The structure the factory produced.
    """
    try:
        return structure_factory(
            str(path),
            keep_water=True,
            only_standard_residues=False,
            # A viewer wants van der Waals radii -- it draws spheres and
            # measures surfaces with them -- and that is also the fast reader:
            # 1239 ms to 25 ms on a 9315-atom structure, because the native
            # parser never builds an IMP hierarchy to walk back out of.
            radii="vdw",
        )
    except TypeError:
        logger.debug(
            "Structure factory does not accept keep_water/only_standard_residues; "
            "loading %s without solvent and hetero residues.",
            path,
        )
        return structure_factory(str(path))


def load_structure_payload(
    path: Path,
    *,
    structure_factory: StructureFactory = None,
) -> tuple[object | None, StructurePayload | None]:
    """Load ``path`` as a ``Structure``, falling back to a parsed PDB backbone.

    Parameters
    ----------
    path : pathlib.Path
        File to load.
    structure_factory : callable or None
        Factory building the core ``Structure`` from a path (a host passes the
        injected one, :func:`structure_factory`). When it is missing or fails,
        the file is parsed directly for coordinates and backbone.

    Returns
    -------
    tuple
        ``(structure, None)`` when the core reader succeeded, otherwise
        ``(None, StructurePayload)``.

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist. The fallback below is for a file this
        reader cannot *parse*, which is a different thing from a file that is
        not there: a mistyped path used to fall through it and arrive as a
        one-atom object at the origin, so `load` reported success, the object
        panel listed the molecule, and the viewport stayed empty.
    """
    if not Path(path).exists():
        raise FileNotFoundError(f"no such file: {path}")

    # A format a plugin registered with its own reader takes the file first
    # (see io/registry.py); the built-in readers below are what ``read=None``
    # entries name.
    from .registry import FORMATS  # noqa: PLC0415 - registry imports this module

    claimed = FORMATS.match(path)
    if claimed is not None and claimed.read is not None:
        return None, claimed.read(Path(path))

    if str(path).lower().endswith(".ihm.npz"):
        from .ihm_snapshot import read_ihm_snapshot  # noqa: PLC0415

        return None, read_ihm_snapshot(path)

    structure = None
    # An RMF is read here rather than by a branch of its own in the window. It
    # used to have one, and so it never received anything the common path
    # learned: its beads were drawn at a single default radius, decimated to a
    # fraction of themselves, and its hierarchy's visibility check boxes moved
    # nothing.
    if str(path).lower().endswith((".rmf", ".rmf3", ".rmf.npz")):
        return None, _parse_rmf(Path(path))

    # An IHM mmCIF goes straight to `ihm`. The core reader has no idea what a
    # bead model is: on one NPC spoke it ground for 34 seconds and then failed,
    # and the fallback did the work anyway. Trying it first costs that every
    # time for nothing.
    #
    # That is a *choice of reader*, not a failure of one, so it must not be
    # announced as a missing factory: every `fetch` of an mmCIF warned that it
    # had fallen back to "the built-in PDB parser" when the dedicated mmCIF
    # reader had in fact read the file, and the GUI raised a degraded-load
    # notice over the top of it.
    #
    # A trajectory is the same situation and was not covered. The core reader
    # opens whatever it is given as text, so a binary trajectory failed on its
    # own magic bytes and the load continued down the fallback with a warning
    # and a full traceback in the log -- for a file the dedicated reader
    # handles perfectly. Nothing was broken in the picture, which is exactly
    # why it survived: the only symptom was noise.
    #
    # The list must track `load_trajectory_frames`. It named the formats of the
    # library that used to sit behind it (`.h5`, `.gro`, `.g96`) and went on
    # naming them after the codecs changed underneath, so it suppressed the
    # warning for three formats ChiSurf can no longer open at all and raised it
    # for the two it now reads -- the exact inversion of what it is for.
    is_mmcif = str(path).lower().endswith((".cif", ".mmcif", ".bcif", ".cif.gz", ".mmcif.gz"))
    is_trajectory = str(path).lower().endswith(TRAJECTORY_SUFFIXES)
    if is_mmcif or is_trajectory:
        structure_factory = None
    elif structure_factory is None:
        logger.warning(
            "No structure factory available for %s; falling back to the "
            "built-in PDB parser (no radius of gyration).",
            path,
        )
    if structure_factory is not None:
        try:
            structure = _read_full_model(structure_factory, path)
        except Exception:
            logger.warning(
                "Structure reader failed for %s; falling back to the built-in "
                "PDB parser (no radius of gyration).",
                path,
                exc_info=True,
            )
            structure = None

    # Reject empty/invalid structures so that callers can fall back to
    # alternative loaders (the DCD trajectory codec).
    if structure is not None:
        try:
            n_atoms = getattr(structure, "n_atoms", None)
        except Exception:
            n_atoms = None
        if isinstance(n_atoms, int) and n_atoms <= 0:
            logger.warning(
                "Structure reader returned an empty structure for %s; falling "
                "back to raw coordinates.",
                path,
            )
            structure = None

    if structure is not None:
        return structure, None

    # mmCIF needs its own reader: fed to the fixed-column PDB parser it yields
    # nothing at all, which is what every `.cif` load did before -- including
    # every `fetch_ihm`, whose files are mmCIF by definition.
    if str(path).lower().endswith((".cif", ".mmcif", ".bcif", ".cif.gz", ".mmcif.gz")):
        file_size = 0
        try:
            file_size = Path(path).stat().st_size
        except Exception:
            pass
        if file_size > 3_000_000 and _mmcif_wants_fast_parser(path):
            try:
                backbone = _parse_mmcif_fast(str(path))
            except Exception:
                try:
                    backbone = _parse_ihm_spheres_fast(path)
                except Exception:
                    backbone = _parse_mmcif_backbone(str(path))
        elif file_size > 3_000_000:
            try:
                backbone = _parse_ihm_spheres_fast(path)
            except Exception:
                try:
                    backbone = _parse_mmcif_backbone(str(path))
                except Exception:
                    backbone = _parse_mmcif_fast(str(path))
        else:
            try:
                backbone = _parse_mmcif_backbone(str(path))
            except Exception:
                backbone = _parse_mmcif_fast(str(path))
    else:
        backbone = _parse_pdb_backbone(str(path))
    coords = backbone.coords
    if coords.ndim != 2 or coords.shape[1] != 3 or coords.shape[0] == 0:
        raise ValueError(f"No valid coordinates in {path}")
    if backbone.trace_coords is None:
        logger.warning(
            "No protein backbone found in %s; the viewer will show bare "
            "coordinates without residues or sequence.",
            path,
        )
    _attach_assembly(path, backbone)
    return None, backbone


def _attach_assembly(path, payload) -> None:
    """Give ``payload`` its PetWorld instance transforms, whichever reader ran.

    Attached here rather than inside a reader because there are three of them
    and the assembly belongs to the *file*, not to whoever happened to parse
    it: the fast path handles the huge all-atom models, `ihm` handles the
    smaller ones, and the same 122 MB file can go either way depending on a
    size threshold. Wiring it into one of them left the other silently
    dropping half a million placements, which is the bug this whole entry is
    about, one level up.

    Idempotent: a reader that already attached its own is left alone.
    """
    try:
        if payload is None or "object_instances" in payload.extras:
            return
        if not _is_yasara_file(path):
            return
        assembly = _read_pet_assembly(path)
        names = assembly.pop("_names", [])
        if assembly:
            payload.extras["object_instances"] = assembly
            payload.extras.setdefault("object_names", names)
    except Exception:
        logger.debug("could not attach assembly for %s", path, exc_info=True)


__all__ = [
    "StructurePayload",
    "open_structure_files",
    "load_structure_payload",
    "load_trajectory_frames",
    "parse_pdb_secondary_structure",
    "TrajectoryFormatError",
    "TRAJECTORY_SUFFIXES",
]
