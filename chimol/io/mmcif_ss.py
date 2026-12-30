"""Read the deposited secondary structure of an mmCIF file.

The mmCIF counterpart of :func:`chimol.io.structure.parse_pdb_secondary_structure`:
helices are rows of ``_struct_conf`` (``conf_type_id`` ``HELX_*``) and strands
rows of ``_struct_sheet_range``. A deposited file -- and one chimol's own
``save x.cif`` wrote -- carries them, and reading them back is what makes a
secondary structure survive a round trip through a file.

Only those two categories are parsed, line by line, so a structure of millions
of atoms costs one pass over its text and no table of its ``atom_site`` rows.
Dependency-free (it runs in a browser tab), like :mod:`chimol.io.cif_tables`,
whose tokeniser it reuses.
"""
from __future__ import annotations

import gzip
import logging
from functools import lru_cache
from pathlib import Path

from .cif_tables import tokens

logger = logging.getLogger(__name__)

__all__ = ["parse_mmcif_secondary_structure", "MMCIF_SUFFIXES"]

#: File names read as mmCIF text here (a ``.gz`` of either is opened as gzip).
MMCIF_SUFFIXES = (".cif", ".mmcif", ".cif.gz", ".mmcif.gz")

_CATEGORIES = ("_struct_conf", "_struct_sheet_range")


def _read_text(path: Path) -> str:
    if path.name.lower().endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as fh:
            return fh.read()
    return path.read_text(encoding="utf-8", errors="ignore")


def _category_rows(text: str) -> dict[str, list[dict[str, str | None]]]:
    """The rows of ``_struct_conf`` and ``_struct_sheet_range``, as dicts.

    Lines outside those categories are skipped without tokenising, which is
    what keeps a large file cheap: only the few lines of the two categories go
    through :func:`chimol.io.cif_tables.tokens`.
    """
    tables: dict[str, list[dict[str, str | None]]] = {}
    lines = text.splitlines()
    i, n = 0, len(lines)

    def owner(item: str) -> str | None:
        category = item.split(".", 1)[0].lower()
        return category if category in _CATEGORIES else None

    while i < n:
        stripped = lines[i].strip()
        low = stripped.lower()
        if low == "loop_" and i + 1 < n and owner(lines[i + 1].strip()):
            category = owner(lines[i + 1].strip())
            items: list[str] = []
            i += 1
            while i < n and lines[i].lstrip().startswith("_"):
                items.append(lines[i].strip().split(".", 1)[1].split()[0].lower())
                i += 1
            body: list[str] = []
            while i < n:
                s = lines[i].strip()
                if s.startswith("_") or s.lower().startswith(("loop_", "data_")) or s == "#":
                    break
                body.append(lines[i])
                i += 1
            values = [None if (not q and t in (".", "?")) else t for t, q in tokens("\n".join(body))]
            rows = tables.setdefault(category, [])
            width = len(items)
            for start in range(0, len(values) - width + 1, width):
                rows.append(dict(zip(items, values[start:start + width])))
            continue
        if stripped.startswith("_") and owner(stripped):
            # A category of one row is written as `_cat.item value` pairs.
            category = owner(stripped)
            row: dict[str, str | None] = {}
            while i < n and lines[i].strip().startswith("_") and owner(lines[i].strip()) == category:
                toks = list(tokens(lines[i]))
                item = toks[0][0].split(".", 1)[1].lower()
                if len(toks) > 1:
                    value, quoted = toks[1]
                    i += 1
                elif i + 1 < n and lines[i + 1].startswith(";"):
                    # a ;-delimited text field on the following lines
                    j = i + 1
                    while j + 1 < n and not lines[j + 1].startswith(";"):
                        j += 1
                    value, quoted = next(tokens("\n".join(lines[i + 1:j + 2])))
                    i = j + 2
                else:
                    value, quoted = "", True
                    i += 1
                row[item] = None if (not quoted and value in (".", "?")) else value
            tables.setdefault(category, []).append(row)
            continue
        i += 1
    return tables


@lru_cache(maxsize=1)
def _tables_of(path: str, _changed: int, _size: int) -> dict[str, list[dict[str, str | None]]]:
    """The rows of one file, kept for the second numbering that a loaded file is asked for."""
    return _category_rows(_read_text(Path(path)))


def parse_mmcif_secondary_structure(
    path: str | Path, numbering: str = "label"
) -> dict[tuple[str, int], str] | None:
    """Read the helices and strands an mmCIF file declares.

    Parameters
    ----------
    path : str or pathlib.Path
        mmCIF file (``.cif``/``.mmcif``, optionally gzipped).
    numbering : {"label", "auth"}
        Which identifiers to key residues by. chimol's own mmCIF readers use
        the ``label_`` chain and residue number; a reader that uses the
        author's wants ``"auth"``. Falls back to the other when a row lacks
        the requested pair.

    Returns
    -------
    dict or None
        ``{(chain_id, residue_number): "H" | "E"}`` covering every residue the
        rows span, or ``None`` when the file declares no secondary structure
        (or cannot be read -- logged, never raised, so a malformed file costs
        the caller only its deposited annotation).
    """
    try:
        stamp = Path(path).stat()
        tables = _tables_of(str(path), stamp.st_mtime_ns, stamp.st_size)
    except Exception:  # noqa: BLE001 - degrade to the computed assignment
        logger.warning("Could not read secondary structure from %s", path, exc_info=True)
        return None

    order = ("label", "auth") if numbering != "auth" else ("auth", "label")
    records: dict[tuple[str, int], str] = {}

    def span(code: str, row: dict) -> None:
        for scheme in order:
            c0 = row.get(f"beg_{scheme}_asym_id")
            c1 = row.get(f"end_{scheme}_asym_id")
            s0 = row.get(f"beg_{scheme}_seq_id")
            s1 = row.get(f"end_{scheme}_seq_id")
            if None in (c0, c1, s0, s1) or c0 != c1:
                continue
            try:
                lo, hi = int(s0), int(s1)
            except ValueError:
                continue
            if hi < lo:
                lo, hi = hi, lo
            for res in range(lo, hi + 1):
                records[(str(c0).strip(), res)] = code
            return

    for row in tables.get("_struct_conf", []):
        kind = str(row.get("conf_type_id") or "").upper()
        # HELX_P (and the HELX_* subtypes); TURN_* and STRN rows are not helices
        if kind.startswith("HELX"):
            span("H", row)
    for row in tables.get("_struct_sheet_range", []):
        span("E", row)
    return records or None
