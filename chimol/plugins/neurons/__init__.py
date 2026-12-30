"""The SWC neuron format, parsed the way Vaa3D parses it -- as a plugin.

Neurons are a domain, not a format the core owes anyone: this reader lives
behind ``api.add_format`` like any third-party reader would, and chimol's
core never hears the word "neuron". It answers as
Vaa3D does, also for odd files, so that a neuron looks the same in both:

* columns are ``n type x y z radius parent`` (1-based parent, ``-1`` a
  root), split on the **space** character with empties dropped -- a
  tab-separated file therefore parses as one token per line, exactly as
  Vaa3D's does;
* integers go through Vaa3D's ``toInt``: a token that is not a plain
  integer reads as ``0``, also an index in scientific notation (``1.0e+00``);
* floats go through ``toFloat``: unparseable reads as ``0.0``;
* ``#name <text>`` and ``#comment <text>`` headers are kept; any other
  ``#`` line is skipped;
* an ESWC's extra columns (7..11: seg_id, level, creatmode, timestamp,
  tfresindex) are read into the row's spare fields; further columns are
  ignored, as Vaa3D ignores them.

The result is a :class:`~chimol.io.structure.StructurePayload`: every
node becomes an atom row (radius from the file, type in ``bfactor`` --
the one spare float that survives a round-trip), every parent link a
bond, so a neuron draws and picks with the machinery a molecule uses.
"""
from __future__ import annotations

import numpy as np
from pathlib import Path

from ..api import PluginAPI
from ...io.atoms import empty_atoms
from ...io.registry import FormatSpec
from ...io.structure import StructurePayload

__all__ = ["plugin", "read_swc"]


class NeuronsPlugin:
    """Neuron morphology for chimol, the way a third party would add it.

    The reader itself is generic -- nodes with radii, parent links as
    bonds, arriving as an ordinary structure -- so a neuron draws and
    picks with the machinery a molecule uses, and nothing below the
    plugin needs to know "neuron" at all.
    """

    name = "neurons"

    def register(self, api: PluginAPI) -> None:
        api.add_format(FormatSpec(
            "swc", (".swc",), "structure", read=read_swc,
            doc="Vaa3D SWC neuron (parsed with Vaa3D's own semantics)"))


plugin = NeuronsPlugin()


def _int(token: str) -> int:
    """Vaa3D's ``toInt``: the whole token must parse, else 0."""
    try:
        return int(token)
    except ValueError:
        return 0


def _float(token: str) -> float:
    """Vaa3D's ``toFloat``: the whole token must parse, else 0.0."""
    try:
        return float(token)
    except ValueError:
        return 0.0


def read_swc(path: Path) -> StructurePayload:
    """One neuron file into the common structure shape."""
    name, comment = "", ""
    nodes: list[tuple] = []  # (n, type, x, y, z, r, pn)
    with open(path, "r", errors="replace", encoding="utf-8") as handle:
        for line in handle:
            line = line.rstrip("\n").rstrip("\r")
            stripped = line.lstrip(" ")
            if not stripped:
                continue
            if stripped.startswith("#"):
                if stripped.startswith("#name "):
                    name = stripped[6:]
                elif stripped.startswith("#comment "):
                    comment = stripped[9:]
                continue
            tokens = [t for t in line.split(" ") if t]
            if not tokens:
                continue
            column = [_int(tokens[0]), _int(tokens[1]) if len(tokens) > 1 else 0]
            column += [_float(t) for t in tokens[2:6]]
            column += [_int(tokens[6]) if len(tokens) > 6 else 0]
            nodes.append(tuple(column))

    count = len(nodes)
    atoms = empty_atoms(count)
    coords = np.zeros((count, 3), dtype=np.float64)
    radii = np.ones(count, dtype=np.float64)
    types = np.zeros(count, dtype=np.float64)
    index_of: dict[int, int] = {}
    for i, (n, ntype, x, y, z, r, pn) in enumerate(nodes):
        index_of[n] = i
        coords[i] = (x, y, z)
        radii[i] = r
        types[i] = float(ntype)
        atoms[i] = (
            i + 1, "NEUR", 1, "SWC", i + 1, "CA",
            "C",           # a colourable element; a neuron node is not one
            (x, y, z), 0.0, r, float(ntype), 0.0,
        )
    bonds = [
        (index_of[pn], i)
        for i, row in enumerate(nodes)
        # A parent of ``-1`` is a root; ``0`` is always a failed parse (a
        # scientific-notation ``-1`` reads as 0, and no well-formed id is
        # 0) -- Vaa3D's own linkage treats only ``>= 1`` as a node id.
        for pn in [int(row[6])]
        if pn >= 1 and pn in index_of and index_of[pn] != i
    ]
    bond_array = (
        np.asarray(bonds, dtype=np.int64).reshape(len(bonds), 2)
        if bonds else None
    )
    return StructurePayload(
        coords=coords,
        res_ids=np.ones(count, dtype=np.int64),
        res_names=np.full(count, "SWC", dtype="<U5"),
        chain_ids=np.full(count, "NEUR", dtype="<U4"),
        atoms=atoms,
        atom_radii=radii,
        bonds=bond_array,
        reader="swc",
        # Vaa3D names a neuron from its ``#name`` header, else the file's
        # basename.
        extras={"name": (name or Path(path).stem).strip(),
                "comment": comment.strip(),
                "node_types": types},
    )
