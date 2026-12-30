"""Pseudobond files: a pair list, and a crosslink table.

Two formats, told apart by their first non-comment line:

**Pair list** (``.pb``, ``.txt``, anything that is not the table below): one
bond per line, two atom specifications and an optional colour, separated by
white space (a specification with spaces in it is quoted)::

    ; comment lines start with ';' or '#'
    ; radius = 0.4          a directive: every later bond's radius (A)
    ; color = orange        ... its colour
    ; dashes = 6            ... the group's dash count (0: solid)
    A/124/CA    B/30/CA
    /A:57@CB    /A:112@CB   red
    "chain A and resi 10 and name CA"  "chain B and resi 7 and name CA"  0.2,0.6,1

An atom specification is PyMOL's slash macro -- ``A/124/CA`` is chain A,
residue 124, atom CA (read from the right, as PyMOL reads a macro without a
leading slash; ``/obj//A/124/CA`` is the full path from the object) -- or
ChimeraX's spelling: ``#2/A:124@CA`` is the second loaded object's chain A,
residue 124, atom CA. Anything else is taken as a selection expression. A
specification naming a whole residue takes its CA (or its first atom).

**Crosslink table** (``.csv``): a header row naming at least ``prot1``,
``res1``, ``prot2``, ``res2`` (any case; xiNET's ``Protein1``/``SeqPos1``
and ``AbsPos1`` spellings are accepted too), one crosslink per row, drawn
Calpha to Calpha. A protein is a chain identifier or an object name; other
columns are kept as the bond's notes.
"""
from __future__ import annotations

import csv
import io
import shlex
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class PairRecord:
    """One bond as written: two atom selections and what the line said."""

    a: str
    b: str
    color: str = ""
    radius: float | None = None
    line: int = 0
    notes: dict = field(default_factory=dict)
    #: A crosslink's two residue numbers; ``a`` and ``b`` are then proteins.
    residues: tuple[str, str] | None = None


@dataclass
class PairFile:
    """A parsed file: its bonds and its group-wide directives."""

    records: list[PairRecord]
    dashes: int | None = None
    kind: str = "pairs"           # "pairs" | "crosslinks"


_CSV_COLUMNS = {
    "prot1": ("prot1", "protein1", "protein 1", "chain1"),
    "res1": ("res1", "residue1", "seqpos1", "abspos1", "pos1"),
    "prot2": ("prot2", "protein2", "protein 2", "chain2"),
    "res2": ("res2", "residue2", "seqpos2", "abspos2", "pos2"),
}


def _terms(model: str, chain: str, resi: str, atom: str, spec: str) -> str:
    terms = [model] if model else []
    if chain:
        terms.append(f"chain {chain}")
    if resi:
        terms.append(f"resi {resi}")
    if atom:
        terms.append(f"name {atom}")
    if not terms:
        raise ValueError(f"cannot read atom specification {spec!r}")
    return " and ".join(terms)


def spec_to_selection(spec: str, object_names: list[str]) -> str:
    """An atom specification as a selection expression.

    ``#2/A:124@CA`` (ChimeraX) and ``A/124/CA`` / ``/obj//A/124/CA``
    (PyMOL's macro) become ``[obj and ]chain A and resi 124 and name CA``;
    ``object_names`` are the loaded objects in panel order (``#1`` is the
    first). Anything else is returned as it is: it is already a selection.
    """
    text = spec.strip()
    if " " not in text and "/" in text and not any(c in text for c in "#:@"):
        parts = text.split("/")
        if text.startswith("/"):
            # The full path, left to right: object, segment, chain, residue, name.
            fields = (parts[1:] + [""] * 5)[:5]
            obj, _segi, chain, resi, atom = fields
        else:
            # Right to left: name, residue, chain, segment, object.
            fields = ([""] * 5 + parts)[-5:]
            obj, _segi, chain, resi, atom = fields
        return _terms(obj, chain, resi, atom, spec)
    if not any(c in text for c in "#:@"):
        return text
    model = chain = resi = atom = ""
    rest = text
    if rest.startswith("#"):
        end = len(rest)
        for stop in "/:@":
            k = rest.find(stop)
            if k > 0:
                end = min(end, k)
        model, rest = rest[1:end], rest[end:]
    if "@" in rest:
        rest, atom = rest.split("@", 1)
    if ":" in rest:
        rest, resi = rest.split(":", 1)
    if rest.startswith("/"):
        chain = rest[1:]
    name = ""
    if model:
        try:
            name = object_names[int(model.split(".")[0]) - 1]
        except (ValueError, IndexError):
            raise ValueError(f"no model #{model}")
    return _terms(name, chain, resi, atom, spec)


def _crosslink_columns(header: list[str]) -> dict[str, int] | None:
    names = [h.strip().lower() for h in header]
    found = {}
    for key, spellings in _CSV_COLUMNS.items():
        for i, name in enumerate(names):
            if name in spellings:
                found[key] = i
                break
    return found if len(found) == 4 else None


def parse_crosslinks(text: str) -> PairFile:
    """A crosslink table: one Calpha-Calpha bond per row."""
    rows = list(csv.reader(io.StringIO(text)))
    rows = [r for r in rows if r and any(c.strip() for c in r)]
    if not rows:
        return PairFile([], kind="crosslinks")
    cols = _crosslink_columns(rows[0])
    if cols is None:
        raise ValueError("a crosslink table needs columns prot1, res1, prot2, res2")
    header = [h.strip() for h in rows[0]]
    records = []
    for n, row in enumerate(rows[1:], start=2):
        try:
            p1, r1 = row[cols["prot1"]].strip(), row[cols["res1"]].strip()
            p2, r2 = row[cols["prot2"]].strip(), row[cols["res2"]].strip()
        except IndexError:
            continue
        if not (p1 and r1 and p2 and r2):
            continue
        notes = {header[i]: row[i] for i in range(min(len(header), len(row)))
                 if i not in cols.values()}
        records.append(PairRecord(a=p1, b=p2, residues=(r1, r2), line=n, notes=notes))
    return PairFile(records, kind="crosslinks")


def parse_pairs(text: str) -> PairFile:
    """A pair list; see the module docstring."""
    records: list[PairRecord] = []
    color, radius, dashes = "", None, None
    for n, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        if line[0] in ";#" and not (line[0] == "#" and len(line) > 1 and line[1].isdigit()):
            body = line[1:].strip()
            if "=" in body:
                key, value = (s.strip().lower() for s in body.split("=", 1))
                if key == "radius":
                    radius = float(value)
                elif key == "color":
                    color = value
                elif key == "dashes":
                    dashes = int(float(value))
            continue
        try:
            parts = shlex.split(line)
        except ValueError as exc:
            raise ValueError(f"line {n}: {exc}")
        if len(parts) < 2:
            raise ValueError(f"line {n}: two atom specifications expected")
        own = " ".join(parts[2:]) if len(parts) > 2 else ""
        records.append(PairRecord(a=parts[0], b=parts[1], color=own or color,
                                  radius=radius, line=n))
    return PairFile(records, dashes=dashes)


def read_pseudobond_file(path) -> PairFile:
    """Parse ``path`` as a crosslink table or a pair list (by its header)."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    first = next((ln for ln in text.splitlines()
                  if ln.strip() and ln.strip()[0] not in ";"), "")
    if "," in first:
        try:
            header = next(csv.reader([first]))
        except StopIteration:
            header = []
        if _crosslink_columns(header) is not None:
            return parse_crosslinks(text)
    return parse_pairs(text)


__all__ = ["PairFile", "PairRecord", "spec_to_selection", "parse_crosslinks",
           "parse_pairs", "read_pseudobond_file"]
