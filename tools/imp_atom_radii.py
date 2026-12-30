"""Write IMP.bff's atom-radius table as chimol data, for hosts without IMP.

    python tools/imp_atom_radii.py imp/modules/bff/src/structure/VdwRadii.cpp

An accessible volume's obstacles are IMP's radii (``IMP::bff::imp_atom_radius``:
residue name and atom name -> radius, 1.7 A when the pair is not listed) times
one scale (owner, 2026-10-12: one atom-radius set for AVs everywhere). A page
has no IMP, so ``chimol/plugins/labelling/imp_atom_radii.json`` carries the
same table. This reads the rows of ``vdwradii_imp_table()`` from IMP.bff's
source and **checks every one against the installed IMP.bff** before writing
-- the table count, the default and each value -- so the file is that
library's table and not a transcription of it. Run it in the environment with
IMP.bff (the ``arm64`` env) whenever IMP.bff's table changes;
``tests/test_av_radii_without_imp.py`` fails when the two disagree.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "chimol" / "plugins" / "labelling" / "imp_atom_radii.json"
ROW = re.compile(r'\{\{"([^"]*)",\s*"([^"]*)"\},\s*([0-9.]+)\}')


def rows_from_source(path: Path) -> list[tuple[str, str, float]]:
    text = path.read_text()
    start = text.index("vdwradii_imp_table()")
    end = text.index("return table;", start)
    return [(r, a, float(v)) for r, a, v in ROW.findall(text[start:end])]


def main(argv: list[str]) -> int:
    import IMP.bff  # noqa: PLC0415 - the check needs the real library

    rows = rows_from_source(Path(argv[0]).expanduser())
    if len(rows) != IMP.bff.get_number_of_imp_atom_radii():
        raise SystemExit(f"{len(rows)} rows read, IMP.bff has {IMP.bff.get_number_of_imp_atom_radii()}")
    table: dict[str, dict[str, float]] = {}
    for res, atom, value in rows:
        if abs(IMP.bff.imp_atom_radius(res, atom) - value) > 1e-12:
            raise SystemExit(f"{res} {atom}: source {value}, IMP.bff {IMP.bff.imp_atom_radius(res, atom)}")
        table.setdefault(res, {})[atom] = value
    payload = {
        "source": "IMP::bff::imp_atom_radius (IMP's all-atom CHARMM radii), checked against the installed IMP.bff",
        "default": IMP.bff.get_imp_atom_default_radius(),
        "default_radius_scale": IMP.bff.AV_DEFAULT_RADIUS_SCALE,
        "radii": table,
    }
    OUT.write_text(json.dumps(payload, indent=0, sort_keys=True) + "\n")
    print(f"{OUT}: {len(rows)} radii")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
