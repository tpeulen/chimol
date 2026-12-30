"""The XYZ format: a count line, a comment line, then ``element x y z`` rows.

What :func:`chimol.io.export.write_xyz` writes and what most quantum-chemistry
and MD tools exchange. Multi-frame files (concatenated blocks) are read as
frames of one object. There is no residue or chain information in the format;
every atom is residue 1 of chain A, named after its element.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .atoms import empty_atoms


def read_xyz(path) -> "object":
    """Read an XYZ file into a :class:`~chimol.io.structure.StructurePayload`."""
    from .structure import StructurePayload  # noqa: PLC0415 - structure imports the registry

    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    frames: list[np.ndarray] = []
    elements: list[str] = []
    i = 0
    while i < len(lines):
        head = lines[i].strip()
        if not head:
            i += 1
            continue
        try:
            n = int(head.split()[0])
        except ValueError as exc:
            raise ValueError(f"{Path(path).name}: line {i + 1} should be an atom count") from exc
        rows = lines[i + 2:i + 2 + n]
        if len(rows) < n:
            raise ValueError(f"{Path(path).name}: frame at line {i + 1} has {len(rows)} of {n} atoms")
        xyz = np.empty((n, 3), dtype=float)
        names = []
        for k, row in enumerate(rows):
            parts = row.split()
            names.append(parts[0])
            xyz[k] = [float(v) for v in parts[1:4]]
        if not frames:
            elements = names
        elif len(names) != len(elements):
            break  # a different molecule; keep what matched
        frames.append(xyz)
        i += 2 + n
    if not frames:
        raise ValueError(f"{Path(path).name}: no atoms")
    n = len(elements)
    atoms = empty_atoms(n)
    atoms["i"] = np.arange(n)
    atoms["atom_id"] = np.arange(1, n + 1)
    atoms["chain"] = "A"
    atoms["res_id"] = 1
    atoms["res_name"] = "UNK"
    symbols = [e.strip().capitalize()[:2] for e in elements]
    atoms["element"] = symbols
    atoms["atom_name"] = [f"{s}{k + 1}"[:5] for k, s in enumerate(symbols)]
    atoms["xyz"] = frames[0]
    atoms["radius"] = 1.6
    return StructurePayload(
        coords=frames[0].copy(),
        atoms=atoms,
        frames=np.stack(frames) if len(frames) > 1 else None,
        reader="xyz",
    )
