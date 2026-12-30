"""``assign_ss_c3_from_file`` reads the file itself: no ChiSurf has to be there."""

from __future__ import annotations

import subprocess
import sys

HELIX = """
import sys

class NoHost:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] == "chisurf":
            raise ImportError("no host here")

sys.meta_path.insert(0, NoHost())
from chimol.analysis import assign_ss_c3_from_file
codes = assign_ss_c3_from_file(sys.argv[1], 16, verbose=False)
assert codes is not None and len(codes) == 16, codes
assert codes.count("H") >= 8, codes
"""


def _helix_pdb(n_res: int = 16) -> str:
    """An ideal alpha helix of alanines: the backbone atoms on their cylinders."""
    from math import cos, radians, sin

    # radius, angle and height of N, CA, C, O of the first residue; 100 degrees, 1.5 A per residue
    atoms = (("N", 1.55, -28.3, -0.87), ("CA", 2.29, 0.0, 0.0), ("C", 1.66, 26.5, 1.12), ("O", 2.03, 22.9, 2.32))
    lines, serial = [], 1
    for i in range(n_res):
        for name, r, phi, z in atoms:
            a = radians(phi + 100.0 * i)
            x, y = r * cos(a), r * sin(a)
            lines.append(
                f"ATOM  {serial:5d}  {name:<3s} ALA A{i + 1:4d}    {x:8.3f}{y:8.3f}{z + 1.5 * i:8.3f}"
                f"  1.00  0.00           {name[0]}"
            )
            serial += 1
    return "\n".join([*lines, "TER", "END", ""])


def test_a_helix_is_found_without_a_host(tmp_path):
    path = tmp_path / "helix.pdb"
    path.write_text(_helix_pdb(), encoding="utf-8")
    run = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", HELIX, str(path)], capture_output=True, text=True
    )
    assert run.returncode == 0, run.stderr[-2000:]
