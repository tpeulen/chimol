"""Fast PDB-IHM sphere loading for the browser's pure-Python runtime."""
from __future__ import annotations

import numpy as np

from chimol.io.structure import (
    _parse_ihm_spheres_fast,
    load_structure_payload,
)

IHM_SPHERES = """\
data_demo
loop_
_entity.id
_entity.type
_entity.src_method
_entity.pdbx_description
1 polymer man Nup84
2 polymer man Nup85
#
loop_
_struct_asym.id
_struct_asym.entity_id
_struct_asym.details
A 1 Nup84.1
B 2 Nup85.1
#
loop_
_ihm_sphere_obj_site.id
_ihm_sphere_obj_site.entity_id
_ihm_sphere_obj_site.seq_id_begin
_ihm_sphere_obj_site.seq_id_end
_ihm_sphere_obj_site.asym_id
_ihm_sphere_obj_site.Cartn_x
_ihm_sphere_obj_site.Cartn_y
_ihm_sphere_obj_site.Cartn_z
_ihm_sphere_obj_site.object_radius
_ihm_sphere_obj_site.rmsf
_ihm_sphere_obj_site.model_id
1 1 1 6 A 10.0 20.0 30.0 4.5 . 1
2 1 7 9 A 11.0 21.0 31.0 3.0 . 1
3 2 2 8 B -5.0 4.0 3.0 6.5 . 1
#
"""


def test_fast_ihm_sphere_parser_keeps_coordinates_radii_and_hierarchy(tmp_path):
    path = tmp_path / "pdbdev_demo.cif"
    path.write_text(IHM_SPHERES)

    payload = _parse_ihm_spheres_fast(path)

    np.testing.assert_allclose(
        payload.coords,
        [[10.0, 20.0, 30.0], [11.0, 21.0, 31.0], [-5.0, 4.0, 3.0]],
    )
    np.testing.assert_allclose(payload.atom_radii, [4.5, 3.0, 6.5])
    assert payload.reader == "mmcif_spheres_fast"
    assert payload.atoms["chain"].tolist() == ["A", "A", "B"]
    assert payload.atoms["res_id"].tolist() == [1, 7, 2]
    assert payload.atoms["res_name"].tolist() == ["BEA", "BEA", "BEA"]

    hierarchy = payload.hierarchy
    assert hierarchy is not None
    assert [node.name for node in hierarchy.children] == ["Nup84", "Nup85"]
    assert hierarchy.children[0].children[0].name == "A (Nup84.1)"
    assert hierarchy.children[0].children[0].atom_indices == [0, 1]
    assert hierarchy.children[1].children[0].atom_indices == [2]


def test_large_bead_only_mmcif_uses_fast_sphere_path(tmp_path):
    path = tmp_path / "pdbdev_large.cif"
    path.write_text("#" + " " * 3_000_000 + "\n" + IHM_SPHERES)

    structure, payload = load_structure_payload(path)

    assert structure is None
    assert payload is not None and payload.reader == "mmcif_spheres_fast"
    assert len(payload.coords) == 3
