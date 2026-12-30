"""`atom_row` builds rows by name; stacked, they equal field-by-field assignment.

It used to build a one-row structured array per atom and assign each field --
1.6 s of a 158k-atom mmCIF read. It now places raw values by position and
leaves the casting to the reader's single ``np.array(rows, dtype=ATOM_DTYPE)``.
"""
from __future__ import annotations

import numpy as np
import pytest

from chimol.io.atoms import ATOM_DTYPE, atom_row


def _assigned(**fields):
    row = np.zeros(1, dtype=ATOM_DTYPE)
    for name, value in fields.items():
        row[name] = value
    return row


@pytest.mark.parametrize("fields", [
    {},
    {"atom_name": "CA", "res_name": "ALA", "chain": "A", "res_id": 12,
     "element": "C", "xyz": (1.5, -2.0, 3.25), "bfactor": 17.5, "radius": 1.7},
    {"res_id": np.int64(-3), "xyz": np.array([0.0, 1.0, 2.0]), "charge": -1},
    {"chain": "A_M2", "element": "FE", "mass": 55.845},
])
def test_stacked_rows_equal_field_assignment(fields):
    stacked = np.array([atom_row(**fields)], dtype=ATOM_DTYPE)
    expected = _assigned(**fields)
    for name in ATOM_DTYPE.names:
        np.testing.assert_array_equal(stacked[name], expected[name])


def test_an_unknown_field_is_refused():
    with pytest.raises(KeyError, match="not atom fields: resname"):
        atom_row(resname="ALA")
