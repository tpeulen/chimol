"""The dye library is flrCIF and reproduces the reference labelizer's Forster radii."""
from chimol.io.cif_tables import read_cif_tables
from chimol.plugins.labelling import dyes


def test_cif_tables_reads_loops_items_quotes_and_text_fields():
    text = """data_x
_one.a 1
_one.b 'two words'
loop_
_t.id
_t.text
_t.missing
1 ;not-a-field .
2
;line one
line two
;
?
"""
    t = read_cif_tables(text)
    assert t["_one"] == [{"a": "1", "b": "two words"}]
    assert t["_t"][0] == {"id": "1", "text": ";not-a-field", "missing": None}
    assert t["_t"][1] == {"id": "2", "text": "line one\nline two", "missing": None}


def test_library_is_flrcif_in_mmfdb_categories():
    tables = read_cif_tables(dyes._TABLE_PATH.read_text())
    for category in ("_flr_probe_list", "_flr_FPS_AV_parameter", "_mmfdb_probe_property",
                     "_mmfdb_probe_spectrum", "_flr_fret_forster_radius"):
        assert tables.get(category), category


def test_presets_carry_the_reference_geometry():
    a647 = dyes.get_dye("Alexa647")
    assert (a647.linker_length, a647.radius1, a647.radius2, a647.simulation_type) == (21.0, 11.0, 4.7, "AV3")
    assert a647.assumed == ()
    # Geometry a dye does not give is the AV default, and says so. It was the
    # reference's own fallback (radii 9, 4.5, 1.5) until 2026-10-11.
    a488 = dyes.get_dye("Alexa488")
    assert a488.assumed
    assert (a488.linker_length, a488.linker_width) == (
        dyes.AV_DEFAULTS["linker_length"], dyes.AV_DEFAULTS["linker_width"])
    assert (a488.radius1, a488.radius2, a488.radius3) == dyes.AV_DEFAULTS["av3_radii"]
    assert a488.simulation_type == "AV3"
    assert dyes.get_dye("atto647n").name == "Atto647N"


def test_forster_radii_are_labelizer_orgs():
    # labelizer.org /backend/foersterRadius, 2026-10-02
    for donor, acceptor, r0 in (("Alexa488", "Alexa647", 53.8), ("Alexa546", "Alexa647", 68.6),
                                ("Cy3B", "Atto647N", 62.4), ("Atto532", "Atto643", 57.5),
                                ("Alexa555", "Cy5", 49.4)):
        assert dyes.forster_radius(donor, acceptor) == r0


def test_stored_forster_radii_follow_from_the_spectra():
    for donor, acceptor in (("Alexa488", "Alexa647"), ("Cy3B", "Atto647N")):
        pd, pa = dyes.photophysics(donor), dyes.photophysics(acceptor)
        (wd, em), (wa, ab) = pd["emission"], pa["absorption"]
        import numpy as np
        grid = np.arange(min(wd.min(), wa.min()), max(wd.max(), wa.max()) + 1)
        r0 = dyes.forster_radius_from_spectra(grid, np.interp(grid, wd, em, 0, 0), pd["quantum_yield"],
                                              np.interp(grid, wa, ab, 0, 0), pa["extinction_coefficient"])
        assert r0 == dyes.forster_radius(donor, acceptor)
    assert dyes.forster_radius("Alexa488", "nonsense") is None


def test_every_assumed_geometry_is_the_av_default():
    """No dye the library marks as defaulted carries numbers of its own."""
    expect = {"linker_length": dyes.AV_DEFAULTS["linker_length"],
              "linker_width": dyes.AV_DEFAULTS["linker_width"],
              "radius1": dyes.AV_DEFAULTS["av3_radii"][0],
              "radius2": dyes.AV_DEFAULTS["av3_radii"][1],
              "radius3": dyes.AV_DEFAULTS["av3_radii"][2]}
    for name, entry in dyes._entries().items():
        for field in entry.get("assumed", ()):
            assert entry[field] == expect[field], (name, field)


def test_the_av_defaults_are_imp_bffs():
    """chimol restates IMP.bff's declaration (it runs where IMP.bff is absent); they agree."""
    import pytest

    bff = pytest.importorskip("IMP.bff")
    d = dyes.AV_DEFAULTS
    assert d["linker_length"] == bff.AV_DEFAULT_LINKER_LENGTH
    assert d["linker_width"] == bff.AV_DEFAULT_LINKER_WIDTH
    assert d["radius1"] == bff.AV_DEFAULT_RADIUS1
    assert d["av3_radii"] == (bff.AV_DEFAULT_AV3_RADIUS1, bff.AV_DEFAULT_AV3_RADIUS2,
                              bff.AV_DEFAULT_AV3_RADIUS3)
    assert d["simulation_grid_resolution"] == bff.AV_DEFAULT_SIMULATION_GRID_RESOLUTION
    assert d["linker_initial_sphere"] == bff.AV_DEFAULT_LINKER_INITIAL_SPHERE
    assert d["allowed_sphere_radius"] == bff.AV_DEFAULT_ALLOWED_SPHERE
    if hasattr(bff, "AV_DEFAULT_RADIUS_SCALE"):  # IMP.bff >= the radius-scale release
        assert d["radius_scale"] == bff.AV_DEFAULT_RADIUS_SCALE
