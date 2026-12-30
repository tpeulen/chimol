"""The SWC neuron reader: what it keeps of a file, and what it makes of odd ones."""
from __future__ import annotations

import numpy as np

from chimol.plugins.neurons import plugin, read_swc


def _write(tmp_path, name, *lines):
    path = tmp_path / name
    path.write_text("\n".join(lines) + "\n")
    return path


def test_a_long_branch_keeps_every_node_radius_and_link(tmp_path):
    rng = np.random.default_rng(7)
    xyz = np.cumsum(rng.normal(size=(500, 3)), axis=0).round(3)
    radii = rng.uniform(0.5, 8.0, size=500).round(3)
    path = _write(tmp_path, "branch.swc", "#name branch.swc", *(
        f"{i + 1} {1 if i == 0 else 3} {x} {y} {z} {r} {i if i else -1}"
        for i, ((x, y, z), r) in enumerate(zip(xyz, radii))))
    payload = read_swc(path)
    assert np.array_equal(payload.coords, xyz)
    assert np.array_equal(payload.atom_radii, radii)
    assert payload.bonds.tolist() == [[i, i + 1] for i in range(499)]  # one root
    assert payload.extras["name"] == "branch.swc"


def test_types_beyond_the_standard_ones_are_kept_and_the_file_names_the_neuron(tmp_path):
    payload = read_swc(_write(
        tmp_path, "markers.swc", "1 274 427.5 353.25 78.0 0.5 -1", "2 274 1 2 3 0.5 -1"))
    assert payload.extras["node_types"].tolist() == [274.0, 274.0]
    assert payload.bonds is None
    assert payload.extras["name"] == "markers"  # no #name line


def test_an_index_in_scientific_notation_reads_as_zero(tmp_path):
    """Vaa3D answers so, and a parent of 0 names nothing: no bond."""
    payload = read_swc(_write(
        tmp_path, "sci.swc",
        "1.0e+00 1.0e+00 0.0e+00 0.0e+00 0.0e+00 1.075e+00 -1.0e+00",
        "2.0e+00 1.0e+00 5.0e-01 2.0e+00 0.0e+00 1.075e+00 1.0e+00"))
    assert payload.extras["node_types"].tolist() == [0.0, 0.0]
    assert payload.coords.tolist() == [[0.0, 0.0, 0.0], [0.5, 2.0, 0.0]]
    assert payload.atom_radii.tolist() == [1.075, 1.075]
    assert payload.bonds is None


def test_the_reader_is_a_plugin_not_core_io():
    """Neurons are a domain: claimed through ``api.add_format``, like any third party."""
    from pathlib import Path

    from chimol.io.registry import FORMATS
    from chimol.plugins import BUILTIN
    from chimol.plugins.api import PluginAPI

    assert "chimol.plugins.neurons:plugin" in BUILTIN
    api = PluginAPI(cmd=None, owner="neurons-test")
    plugin.register(api)
    assert api.formats == ["swc"]
    claimed = FORMATS.match(Path("anything.swc"))
    assert claimed is not None and claimed.name == "swc"
    assert claimed.read is read_swc
    # (no unload: PluginAPI needs a live cmd for reversal -- the real
    # registry entry comes from BUILTIN when Cmd loads plugins)


def test_plain_integer_swc_bonds_and_eswc_columns():
    """A well-formed file: every parent bonds, ESWC spare columns parse."""
    import tempfile
    text = "\n".join([
        "#name little",
        "#comment a check",
        "##n,type,x,y,z,radius,parent",
        "1 1 1.0 2.0 3.0 1.5 -1 7 2 1 99.5 3",
        "2 3 4.0 5.0 6.0 0.25 1",
    ]) + "\n"
    with tempfile.NamedTemporaryFile("w", suffix=".swc", delete=False) as fh:
        fh.write(text)
        path = fh.name
    payload = read_swc(path)
    assert payload.extras["name"] == "little"
    assert payload.extras["comment"] == "a check"
    assert payload.bonds.tolist() == [[0, 1]]
    # 12 columns: seg_id=7, level=2, creatmode=1, timestamp=99.5, tfresindex=3
    # land in bfactor's slot for the type (see read_swc); the row must at
    # least not lose the parent link or the node count over them.
    assert len(payload.coords) == 2
