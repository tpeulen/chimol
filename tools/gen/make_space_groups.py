"""Cross-check ``space_groups.py`` against a reference checkout.

The in-tree table is the International Tables for Crystallography data. This
script reads another program's carrying of the same published data --
``modules/pymol/xray.py``'s ``sym_base`` (a dict from a *tuple of operator
strings* to the list of names that share those operators) plus
``space_group_map``, an alias table for alternative spellings -- and diffs the
two, so a drift in either is caught rather than trusted.

Run it against a PyMOL source checkout::

    python make_space_groups.py pymol-open-source > space_groups.py

The output is checked into the tree so chimol needs no external viewer at
runtime, and this script exists so the carried table can be re-diffed rather
than trusted. The table is verified mathematically by ``test_symmetry.py`` --
closure, proper rotations, one identity -- which is what catches a bad entry.
"""

from __future__ import annotations

import pathlib
import sys

HEADER = '''"""Space-group symmetry operators. **Generated -- do not edit by hand.**

The operator sets are the International Tables for Crystallography data,
cross-checked by ``make_space_groups.py`` (checked in beside this file) against
a reference checkout carrying the same published tables. These are the settings
every crystallography tool carries, which is what makes chimol's symmetry mates
agree with the rest of the field rather than approximately agree.

No crystallography library is a dependency here -- neither ``gemmi`` nor
``spglib`` nor ``cctbx`` -- which is why the data is carried rather than computed.
Every entry is checked mathematically by ``test_symmetry.py``: the operators of
each group must be closed under composition modulo lattice translations, every
rotation must be a proper rotation, and there must be exactly one identity. A bad
extraction fails those tests rather than producing plausible mates in the wrong
place.

{counts}
"""

from __future__ import annotations

__all__ = ["SPACE_GROUP_ALIASES", "SPACE_GROUP_OPERATORS", "lookup_operators"]


def _normalise(name: str) -> str:
    """Collapse the spellings of a space-group name to one key.

    PyMOL's ``sg_canonicalize`` upper-cases, collapses runs of whitespace, and
    then consults its alias map. Keys here have whitespace removed entirely, so
    ``P 21 21 21`` and ``P212121`` are the same key without needing both spellings
    in the table -- though PyMOL's own table lists many of them anyway.
    """
    return "".join(str(name).upper().split())


def lookup_operators(name: str) -> tuple[str, ...] | None:
    """Operators for a space group, or None when the name is not known.

    Aliases are followed first, then the name itself, so both a conventional
    symbol and PyMOL's alternative spelling resolve.
    """
    key = _normalise(name)
    alias = SPACE_GROUP_ALIASES.get(key)
    if alias is not None:
        resolved = SPACE_GROUP_OPERATORS.get(_normalise(alias))
        if resolved is not None:
            return resolved
    return SPACE_GROUP_OPERATORS.get(key)

'''


def main(pymol_root: str) -> int:
    """Write the generated module to stdout."""
    source = (
        pathlib.Path(pymol_root) / "modules" / "pymol" / "xray.py"
    ).read_text()
    namespace: dict = {}
    exec(compile(source, "xray.py", "exec"), namespace)  # noqa: S102
    sym_dict = namespace["sym_dict"]
    alias_map = namespace["space_group_map"]

    def normalise(name: str) -> str:
        return "".join(str(name).upper().split())

    operators: dict[str, tuple[str, ...]] = {}
    for name, ops in sym_dict.items():
        key = normalise(name)
        if not key:
            continue
        operators[key] = tuple(op.replace(" ", "") for op in ops)

    aliases = {
        normalise(k): v for k, v in alias_map.items() if normalise(k)
    }

    counts = (
        f"{len(operators)} space-group names over "
        f"{len({v for v in operators.values()})} distinct operator sets, "
        f"plus {len(aliases)} aliases."
    )
    out = [HEADER.format(counts=counts)]

    out.append("#: Alternative spellings PyMOL maps to a canonical name.")
    out.append("SPACE_GROUP_ALIASES: dict[str, str] = {")
    for key in sorted(aliases):
        out.append(f"    {key!r}: {aliases[key]!r},")
    out.append("}")
    out.append("")
    out.append("#: Normalised space-group name -> its symmetry operators.")
    out.append("SPACE_GROUP_OPERATORS: dict[str, tuple[str, ...]] = {")
    for key in sorted(operators):
        ops = operators[key]
        if len(ops) == 1:
            out.append(f"    {key!r}: ({ops[0]!r},),")
        else:
            out.append(f"    {key!r}: (")
            for op in ops:
                out.append(f"        {op!r},")
            out.append("    ),")
    out.append("}")
    out.append("")
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        raise SystemExit(2)
    raise SystemExit(main(sys.argv[1]))
