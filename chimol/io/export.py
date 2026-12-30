"""Writing structures back out — PDB and mmCIF.

Without this chimol is a one-way street: it can show a structure but not hand one
back, so any transform, any deleted water, any renumbering is trapped inside the
viewer. That made ``save`` the single largest hole in replacing PyMOL, ahead of
any representation.

The writers deliberately serialise **what the viewer holds**, not the file it came
from: coordinates as currently transformed, atoms as currently present. Rewriting
the source file would silently discard exactly the work a user wants to keep. The
viewer stores coordinates centred and scaled for rendering, so
:func:`unscale_coordinates` puts them back into Angstrom about the original
origin first — writing scene units into a PDB would produce a file that loads
somewhere else entirely.

PyMOL's own rule is followed for the format: chosen from the extension, and an
unrecognised extension writes PDB rather than failing (``pymol/exporting.py``:
"If the file format is not recognized, then a PDB file is written by default").
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

__all__ = [
    "format_for_path",
    "secondary_structure_segments",
    "unscale_coordinates",
    "write_pdb",
    "write_mmcif",
    "write_structure",
    "write_xyz",
]

#: Extensions PyMOL maps to a molecular format, and what we write for each.
_MOLECULAR_FORMATS = {
    ".pdb": "pdb",
    ".ent": "pdb",
    ".pqr": "pdb",
    ".cif": "mmcif",
    ".mmcif": "mmcif",
    ".xyz": "xyz",
}

#: Molecular formats chimol reads elsewhere but has no writer for. PyMOL's
#: "unknown extension writes PDB" rule is kept for *unknown* extensions, but
#: for these it produced a file named ``.sdf`` holding PDB records -- valid in
#: no program that trusts the extension, and silent about it.
UNWRITABLE_MOLECULAR = frozenset({
    ".sdf", ".sd", ".mol", ".mol2", ".gro", ".mmtf", ".bcif", ".psf", ".crd", ".smi",
})

#: Residue names written as ``HETATM`` rather than ``ATOM``.
_SOLVENT = {"HOH", "WAT", "DOD", "H2O", "SOL", "TIP3"}


def format_for_path(path: str | Path) -> str:
    """Pick the output format from the extension, PyMOL's way.

    Parameters
    ----------
    path : str or pathlib.Path
        Target file name.

    Returns
    -------
    str
        ``"pdb"`` or ``"mmcif"``. An unrecognised extension gives ``"pdb"``,
        matching PyMOL rather than raising: a typo in the extension should still
        produce a usable file.
    """
    return _MOLECULAR_FORMATS.get(Path(path).suffix.lower(), "pdb")


def unscale_coordinates(
    coords: np.ndarray, scale: float = 1.0, centre: np.ndarray | None = None
) -> np.ndarray:
    """Undo the viewer's centring and scaling, back to Angstrom.

    The viewer works in scene units about the origin; a file has to carry the
    coordinates the rest of the world uses. Getting this wrong writes a file that
    loads at the wrong size and position, which is worse than not writing one.

    Parameters
    ----------
    coords : numpy.ndarray
        ``(N, 3)`` scene-unit coordinates.
    scale : float
        Scene units per Angstrom.
    centre : numpy.ndarray, optional
        The original centre that was subtracted.

    Returns
    -------
    numpy.ndarray
        ``(N, 3)`` coordinates in Angstrom.
    """
    out = np.asarray(coords, dtype=float)
    if scale and abs(float(scale)) > 1e-12:
        out = out / float(scale)
    if centre is not None:
        out = out + np.asarray(centre, dtype=float).reshape(3)
    return out


def _field(atoms: np.ndarray, name: str, default):
    """Read a field from a structured array, or broadcast a default."""
    names = atoms.dtype.names or ()
    if name in names:
        return atoms[name]
    return np.full(len(atoms), default)


def _is_hetatm(res_names: np.ndarray, elements: np.ndarray) -> np.ndarray:
    """Which records are ``HETATM``: solvent, or anything not a standard residue.

    A viewer cannot always know a residue's polymer status, so this errs toward
    ``ATOM`` for anything with a three-letter name that is not solvent — a
    misfiled ligand still round-trips, whereas a mislabelled backbone would break
    the chain for whatever reads the file next.
    """
    names = np.char.upper(np.char.strip(res_names.astype(str)))
    return np.isin(names, list(_SOLVENT))


#: Per-residue codes read as a helix or a strand; anything else is coil. chimol's
#: assigner emits H/E/C, DSSP's full alphabet adds G/I (helices) and B (bridge),
#: and PyMOL spells a strand ``S`` -- all are accepted so a caller need not
#: translate first.
_HELIX_CODES = frozenset("HGI")
_STRAND_CODES = frozenset("EBS")


def secondary_structure_segments(
    atoms: np.ndarray,
    keep: np.ndarray,
    secondary_structure: Mapping | None,
) -> list[tuple[str, str, int, str, int, str, int]]:
    """Runs of helix and strand among the residues about to be written.

    Parameters
    ----------
    atoms : numpy.ndarray
        Structured atom array (``chain``, ``res_id``, ``res_name`` are read).
    keep : numpy.ndarray
        Boolean mask of the atoms being written; a residue is in the file when
        any of its atoms is.
    secondary_structure : mapping or None
        ``{(chain, residue_number): code}`` -- the per-residue assignment the
        viewer holds, from the file it read or from ``dss``.

    Returns
    -------
    list of tuple
        ``(kind, chain, first_resi, first_resn, last_resi, last_resn, length)``
        with ``kind`` ``"H"`` or ``"E"``, in file order. A run ends at a chain
        change, a change of kind, or a gap in the residue numbering -- the
        readers fill every number between a record's ends, so a run bridging a
        gap would invent residues.
    """
    if not secondary_structure or not len(atoms):
        return []
    chains = np.char.strip(_field(atoms, "chain", "A").astype(str))
    res_ids = np.asarray(_field(atoms, "res_id", 1)).astype(int, copy=False)
    res_names = np.char.strip(_field(atoms, "res_name", "UNK").astype(str))

    residues: list[tuple[str, int, str]] = []
    seen: set[tuple[str, int]] = set()
    for i in np.nonzero(keep)[0]:
        key = (str(chains[i]), int(res_ids[i]))
        if key not in seen:
            seen.add(key)
            residues.append((key[0], key[1], str(res_names[i])))

    segments: list[list] = []
    for chain, resi, resn in residues:
        code = str(secondary_structure.get((chain, resi), "") or "").strip().upper()[:1]
        kind = "H" if code in _HELIX_CODES else "E" if code in _STRAND_CODES else ""
        last = segments[-1] if segments else None
        if (
            kind
            and last is not None
            and last[0] == kind
            and last[1] == chain
            and last[4] == resi - 1
        ):
            last[4], last[5], last[6] = resi, resn, last[6] + 1
        elif kind:
            segments.append([kind, chain, resi, resn, resi, resn, 1])
        else:
            # a coil residue closes the run before it
            segments.append(["", chain, resi, resn, resi, resn, 1])
    return [tuple(seg) for seg in segments if seg[0]]


def _pdb_ss_records(segments) -> list[str]:
    """``HELIX`` and ``SHEET`` records in PDB column format.

    The per-residue assignment says which residues are strands, not how the
    strands pair, so each strand is written as a sheet of its own
    (``numStrands`` 1, ``sense`` 0) -- a valid record every reader accepts,
    and the per-residue assignment it encodes is exactly what was held.
    """
    lines: list[str] = []
    helix = 0
    for kind, chain, r0, n0, r1, n1, length in segments:
        if kind != "H":
            continue
        helix += 1
        c = (chain or "A")[:1]
        # HELIX: serNum 8-10, helixID 12-14, init 16-18/20/22-25, end
        # 28-30/32/34-37, helixClass 39-40 (1 = right-handed alpha), length 72-76.
        lines.append(
            "HELIX  %3d %3s %3s %1s %4d  %3s %1s %4d %2d%30s %5d    \n"  # noqa: UP031
            % (helix % 1000, str(helix % 1000), n0[:3], c, r0 % 10000,
               n1[:3], c, r1 % 10000, 1, "", length)
        )
    strand = 0
    for kind, chain, r0, n0, r1, n1, _length in segments:
        if kind != "E":
            continue
        strand += 1
        c = (chain or "A")[:1]
        # SHEET: strand 8-10, sheetID 12-14, numStrands 15-16, init 18-20/22/23-26,
        # end 29-31/33/34-37, sense 39-40.
        lines.append(
            "SHEET  %3d %3s%2d %3s %1s%4d  %3s %1s%4d  %1d%30s\n"  # noqa: UP031
            % (1, _sheet_id(strand), 1, n0[:3], c, r0 % 10000,
               n1[:3], c, r1 % 10000, 0, "")
        )
    return lines


def _sheet_id(n: int) -> str:
    """A three-character sheet identifier for the n-th (1-based) strand."""
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    if n <= 26:
        return alphabet[n - 1]
    return str(n % 1000)


def _mmcif_ss_loops(segments) -> list[str]:
    """``_struct_conf`` (helices) and ``_struct_sheet_range`` (strands) loops.

    Label and author identifiers are written alike, because the ``atom_site``
    loop this writer emits carries one chain and one residue number per atom
    and those are what both readers key on. Each strand is a one-strand sheet,
    for the reason given in :func:`_pdb_ss_records`.
    """
    out: list[str] = []
    helices = [s for s in segments if s[0] == "H"]
    strands = [s for s in segments if s[0] == "E"]
    if helices:
        out += [
            "loop_\n",
            "_struct_conf_type.id\n",
            "HELX_P\n",
            "#\n",
            "loop_\n",
            "_struct_conf.conf_type_id\n",
            "_struct_conf.id\n",
            "_struct_conf.pdbx_PDB_helix_id\n",
            "_struct_conf.beg_label_comp_id\n",
            "_struct_conf.beg_label_asym_id\n",
            "_struct_conf.beg_label_seq_id\n",
            "_struct_conf.end_label_comp_id\n",
            "_struct_conf.end_label_asym_id\n",
            "_struct_conf.end_label_seq_id\n",
            "_struct_conf.beg_auth_comp_id\n",
            "_struct_conf.beg_auth_asym_id\n",
            "_struct_conf.beg_auth_seq_id\n",
            "_struct_conf.end_auth_comp_id\n",
            "_struct_conf.end_auth_asym_id\n",
            "_struct_conf.end_auth_seq_id\n",
            "_struct_conf.pdbx_PDB_helix_class\n",
            "_struct_conf.pdbx_PDB_helix_length\n",
        ]
        for n, (_k, chain, r0, n0, r1, n1, length) in enumerate(helices, start=1):
            c = chain or "A"
            out.append(
                f"HELX_P HELX_P{n} {n} {n0 or 'UNK'} {c} {r0} {n1 or 'UNK'} {c} {r1} "
                f"{n0 or 'UNK'} {c} {r0} {n1 or 'UNK'} {c} {r1} 1 {length}\n"
            )
        out.append("#\n")
    if strands:
        out += [
            "loop_\n",
            "_struct_sheet.id\n",
            "_struct_sheet.number_strands\n",
        ]
        out += [f"S{n} 1\n" for n in range(1, len(strands) + 1)]
        out += [
            "#\n",
            "loop_\n",
            "_struct_sheet_range.sheet_id\n",
            "_struct_sheet_range.id\n",
            "_struct_sheet_range.beg_label_comp_id\n",
            "_struct_sheet_range.beg_label_asym_id\n",
            "_struct_sheet_range.beg_label_seq_id\n",
            "_struct_sheet_range.end_label_comp_id\n",
            "_struct_sheet_range.end_label_asym_id\n",
            "_struct_sheet_range.end_label_seq_id\n",
            "_struct_sheet_range.beg_auth_comp_id\n",
            "_struct_sheet_range.beg_auth_asym_id\n",
            "_struct_sheet_range.beg_auth_seq_id\n",
            "_struct_sheet_range.end_auth_comp_id\n",
            "_struct_sheet_range.end_auth_asym_id\n",
            "_struct_sheet_range.end_auth_seq_id\n",
        ]
        for n, (_k, chain, r0, n0, r1, n1, _length) in enumerate(strands, start=1):
            c = chain or "A"
            out.append(
                f"S{n} 1 {n0 or 'UNK'} {c} {r0} {n1 or 'UNK'} {c} {r1} "
                f"{n0 or 'UNK'} {c} {r0} {n1 or 'UNK'} {c} {r1}\n"
            )
        out.append("#\n")
    return out


def _mmcif_entity_loops(chains, res_ids, res_names, keep) -> list[str]:
    """``_entity``, ``_struct_asym`` and ``_entity_poly_seq`` for the written chains.

    A reader built on python-ihm (chimol's own) takes a chain's identifier
    from ``_struct_asym`` and a residue's name from its entity's sequence,
    indexed by ``label_seq_id``; with ``atom_site`` alone every chain came
    back unnamed and every residue nameless, so a chimol-written mmCIF lost
    its chains -- and with them anything keyed on ``(chain, residue)``, such
    as the secondary structure -- on the way back in. One entity per chain;
    residues numbered below 1 cannot be indexed and keep only ``atom_site``.
    """
    order: list[str] = []
    seqs: dict[str, dict[int, str]] = {}
    for i in np.nonzero(keep)[0]:
        chain = chains[i].strip() or "A"
        if chain not in seqs:
            order.append(chain)
            seqs[chain] = {}
        number = int(res_ids[i])
        if number >= 1:
            seqs[chain].setdefault(number, res_names[i].strip() or "UNK")
    if not order:
        return []
    out = ["loop_\n", "_entity.id\n", "_entity.type\n"]
    out += [f"{n} polymer\n" for n in range(1, len(order) + 1)]
    out += ["#\n", "loop_\n", "_struct_asym.id\n", "_struct_asym.entity_id\n"]
    out += [f"{chain} {n}\n" for n, chain in enumerate(order, start=1)]
    out += ["#\n", "loop_\n", "_entity_poly_seq.entity_id\n",
            "_entity_poly_seq.num\n", "_entity_poly_seq.mon_id\n"]
    for n, chain in enumerate(order, start=1):
        out += [f"{n} {num} {mon}\n" for num, mon in sorted(seqs[chain].items())]
    out.append("#\n")
    return out


def write_pdb(
    path: str | Path,
    atoms: np.ndarray,
    coords: np.ndarray,
    *,
    mask: np.ndarray | None = None,
    title: str | None = None,
    secondary_structure: Mapping | None = None,
) -> int:
    """Write ``ATOM``/``HETATM`` records in PDB column format.

    Parameters
    ----------
    path : str or pathlib.Path
        Target file.
    atoms : numpy.ndarray
        Structured atom array; ``atom_name``, ``res_name``, ``chain``,
        ``res_id`` and ``element`` are used when present.
    coords : numpy.ndarray
        ``(N, 3)`` coordinates **in Angstrom**, aligned with ``atoms``.
    mask : numpy.ndarray, optional
        Boolean selection; only the marked atoms are written.
    title : str, optional
        Written as a ``TITLE`` record.
    secondary_structure : mapping, optional
        ``{(chain, residue_number): code}``; helices and strands among the
        written residues become ``HELIX``/``SHEET`` records ahead of the atoms,
        where :func:`chimol.io.structure.parse_pdb_secondary_structure` (and
        every other reader) looks for them.

    Returns
    -------
    int
        Number of atom records written.

    Raises
    ------
    ValueError
        If the atoms and coordinates do not line up.
    """
    xyz = np.asarray(coords, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or xyz.shape[0] != len(atoms):
        raise ValueError(
            f"coords {xyz.shape} does not match {len(atoms)} atoms"
        )

    keep = np.ones(len(atoms), dtype=bool) if mask is None else np.asarray(
        mask, dtype=bool
    )
    if keep.shape[0] != len(atoms):
        raise ValueError("mask length does not match the atom count")

    names = _field(atoms, "atom_name", "C").astype(str)
    res_names = _field(atoms, "res_name", "UNK").astype(str)
    chains = _field(atoms, "chain", "A").astype(str)
    # A PDB file has one column for the chain; an mmCIF asym id runs A..Z then
    # AA, AB, ... The truncation below is forced by the format, but two chains
    # that differ only after the first character become one here, and that is
    # worth saying rather than leaving to be discovered in whatever reads the
    # file. The mmCIF writer below keeps them whole.
    long_chains = sorted({c.strip() for c in chains if len(c.strip()) > 1})
    if long_chains:
        logger.warning(
            "PDB has one column for the chain: %d identifier(s) are truncated to "
            "their first character (%s%s), so chains differing only after it "
            "become indistinguishable. Export mmCIF to keep them.",
            len(long_chains), ", ".join(long_chains[:5]),
            ", ..." if len(long_chains) > 5 else "",
        )
    res_ids = np.asarray(_field(atoms, "res_id", 1)).astype(int, copy=False)
    elements = _field(atoms, "element", "").astype(str)
    hetatm = _is_hetatm(res_names, elements)

    lines: list[str] = []
    if title:
        lines.append(f"TITLE     {str(title)[:70]}\n")
    lines += _pdb_ss_records(secondary_structure_segments(atoms, keep, secondary_structure))

    serial = 0
    for i in np.nonzero(keep)[0]:
        serial += 1
        name = names[i].strip()[:4]
        # PDB puts a one- or two-letter element name in column 14, not 13, so
        # that a four-character name like "HD11" still lines up.
        atom_field = f"{name:<4}" if len(name) >= 4 else f" {name:<3}"
        element = elements[i].strip().upper()[:2]
        if not element:
            element = "".join(c for c in name if c.isalpha())[:1].upper()
        # Percent formatting rather than f-strings: PDB is a fixed-column
        # format, and the widths read far more clearly written out like this.
        lines.append(
            "%-6s%5d %-4s%1s%3s %1s%4d%1s   %8.3f%8.3f%8.3f%6.2f%6.2f"  # noqa: UP031
            "          %2s\n"
            % (
                "HETATM" if hetatm[i] else "ATOM",
                serial % 100000,
                atom_field,
                " ",
                res_names[i].strip()[:3],
                (chains[i].strip() or "A")[:1],
                int(res_ids[i]) % 10000,
                " ",
                xyz[i, 0],
                xyz[i, 1],
                xyz[i, 2],
                1.0,
                0.0,
                element,
            )
        )
    lines.append("END\n")

    Path(path).write_text("".join(lines), encoding="utf-8")
    return serial


def write_mmcif(
    path: str | Path,
    atoms: np.ndarray,
    coords: np.ndarray,
    *,
    mask: np.ndarray | None = None,
    name: str = "chimol",
    secondary_structure: Mapping | None = None,
) -> int:
    """Write a minimal mmCIF with a single ``atom_site`` loop.

    Only the columns a reader needs to reconstruct the model are emitted. mmCIF
    matters here for one specific reason: it has **no 4-character residue-number
    limit**, so a structure that would silently wrap around in PDB format
    survives.

    Parameters
    ----------
    path : str or pathlib.Path
        Target file.
    atoms : numpy.ndarray
        Structured atom array.
    coords : numpy.ndarray
        ``(N, 3)`` coordinates in Angstrom.
    mask : numpy.ndarray, optional
        Boolean selection.
    name : str, optional
        Data block name.
    secondary_structure : mapping, optional
        ``{(chain, residue_number): code}``; helices are written as
        ``_struct_conf`` (``HELX_P``) and strands as ``_struct_sheet_range``.

    Returns
    -------
    int
        Number of atom records written.
    """
    xyz = np.asarray(coords, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or xyz.shape[0] != len(atoms):
        raise ValueError(
            f"coords {xyz.shape} does not match {len(atoms)} atoms"
        )
    keep = np.ones(len(atoms), dtype=bool) if mask is None else np.asarray(
        mask, dtype=bool
    )

    names = _field(atoms, "atom_name", "C").astype(str)
    res_names = _field(atoms, "res_name", "UNK").astype(str)
    chains = _field(atoms, "chain", "A").astype(str)
    res_ids = np.asarray(_field(atoms, "res_id", 1)).astype(int, copy=False)
    elements = _field(atoms, "element", "C").astype(str)
    hetatm = _is_hetatm(res_names, elements)

    out = [
        f"data_{name}\n",
        "#\n",
        *_mmcif_entity_loops(chains, res_ids, res_names, keep),
        *_mmcif_ss_loops(secondary_structure_segments(atoms, keep, secondary_structure)),
        "loop_\n",
        "_atom_site.group_PDB\n",
        "_atom_site.id\n",
        "_atom_site.type_symbol\n",
        "_atom_site.label_atom_id\n",
        "_atom_site.label_comp_id\n",
        "_atom_site.label_asym_id\n",
        "_atom_site.label_seq_id\n",
        "_atom_site.Cartn_x\n",
        "_atom_site.Cartn_y\n",
        "_atom_site.Cartn_z\n",
        "_atom_site.occupancy\n",
        "_atom_site.B_iso_or_equiv\n",
    ]

    serial = 0
    for i in np.nonzero(keep)[0]:
        serial += 1
        element = elements[i].strip().upper() or "C"
        out.append(
            "%s %d %s %s %s %s %d %.3f %.3f %.3f 1.000 0.000\n"  # noqa: UP031
            % (
                "HETATM" if hetatm[i] else "ATOM",
                serial,
                element,
                names[i].strip() or "C",
                res_names[i].strip() or "UNK",
                chains[i].strip() or "A",
                int(res_ids[i]),
                xyz[i, 0],
                xyz[i, 1],
                xyz[i, 2],
            )
        )
    out.append("#\n")
    Path(path).write_text("".join(out), encoding="utf-8")
    return serial


def write_structure(
    path: str | Path,
    atoms: np.ndarray,
    coords: np.ndarray,
    *,
    mask: np.ndarray | None = None,
    title: str | None = None,
    secondary_structure: Mapping | None = None,
) -> tuple[str, int]:
    """Write ``atoms`` in whichever format ``path``'s extension names.

    ``secondary_structure`` (``{(chain, residue_number): code}``) is written as
    HELIX/SHEET records or ``_struct_conf``/``_struct_sheet_range``; XYZ has
    nowhere to put it.

    Returns
    -------
    tuple
        ``(format, n_written)``.
    """
    suffix = Path(path).suffix.lower()
    if suffix in UNWRITABLE_MOLECULAR:
        raise ValueError(
            f"no {suffix} writer; chimol writes structures as .pdb, .pqr, .cif or .xyz"
        )
    fmt = format_for_path(path)
    if fmt == "xyz":
        return fmt, write_xyz(path, atoms, coords, mask=mask, title=title)
    if fmt == "mmcif":
        return fmt, write_mmcif(
            path, atoms, coords, mask=mask, name=Path(path).stem or "chimol",
            secondary_structure=secondary_structure,
        )
    return fmt, write_pdb(
        path, atoms, coords, mask=mask, title=title,
        secondary_structure=secondary_structure,
    )


def write_xyz(path: str | Path, atoms: np.ndarray, coords: np.ndarray, *,
              mask: np.ndarray | None = None, title: str | None = None) -> int:
    """Write the XYZ format: a count, a comment line, then ``element x y z``.

    Returns
    -------
    int
        Atoms written.
    """
    xyz = np.asarray(coords, dtype=float)
    keep = np.ones(len(xyz), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    names = atoms["element"] if "element" in (atoms.dtype.names or ()) else \
        np.array(["X"] * len(atoms))
    lines = [str(int(keep.sum())), (title or "chimol export").replace("\n", " ")]
    for element, (x, y, z) in zip(np.asarray(names)[keep], xyz[keep]):
        symbol = str(element).strip().capitalize() or "X"
        lines.append(f"{symbol:<2s} {x:12.5f} {y:12.5f} {z:12.5f}")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return int(keep.sum())
