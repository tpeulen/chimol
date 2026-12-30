"""Write the dye library ``chimol/plugins/labelling/dyes.cif`` from the reference labelizer.

    python tools/port_reference_dyes.py [labelizer-backend/src_labelizer/labelizer/resources/fluorophores]

The source is the reference labelizer (Gebhardt et al., Nat. Commun. 16, 3305,
2025; labelizer.org): one ``<dye>.fluo`` per dye (quantum yield ``QY``,
extinction coefficient ``EC``, optionally the accessible-volume geometry
``para_ll``, ``para_lw``, ``para_r1..3``) and ``<dye>.csv`` (wavelength,
emission, absorption, from FPbase). Geometry a dye does not give takes the
reference's own fallbacks (``fluorophore.py``: 20, 4.5, 9.0, 4.5, 1.5 A) and
says so in the probe's ``details``.

The output is flrCIF in the categories MMFDB itself exports and imports, so the
library goes into (and comes out of) the database unchanged:

=================================  ===========================================
``_flr_probe_list``                one row per dye
``_flr_FPS_AV_parameter``          its accessible-volume geometry; ``id`` is
                                   the ``probe_id`` (one parameter set per dye)
``_mmfdb_probe_property``          quantum yield, extinction coefficient
``_mmfdb_probe_spectrum``          emission and absorption, 1 nm
``_flr_fret_forster_radius``       R0 of every donor/acceptor pair
=================================  ===========================================

The spectra are resampled as the reference does (``_interpolate_spectrum``:
zero-padded, cubic, 1 nm), and R0 is the reference's formula
(:func:`chimol.plugins.labelling.dyes.forster_radius_from_spectra`), so the
library reproduces labelizer.org's Forster radii.
"""
from __future__ import annotations

import csv
import math
import pathlib
import sys

import numpy as np
from scipy.interpolate import interp1d

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from chimol.plugins.labelling.dyes import (  # noqa: E402
    AV_DEFAULTS, INDEX_OF_REFRACTION, KAPPA_SQUARED, forster_radius_from_spectra,
)

#: Geometry a reference dye does not give takes the AV defaults (an AV3, as the
#: reference's three-radius rows are), not the reference's own fallback
#: (20 / 4.5 / 9, 4.5, 1.5): owner, 2026-10-11, "all use same defaults".
FALLBACK = {"linker_length": AV_DEFAULTS["linker_length"],
            "linker_width": AV_DEFAULTS["linker_width"],
            "probe_radius_1": AV_DEFAULTS["av3_radii"][0],
            "probe_radius_2": AV_DEFAULTS["av3_radii"][1],
            "probe_radius_3": AV_DEFAULTS["av3_radii"][2]}
KEYS = {"para_ll": "linker_length", "para_lw": "linker_width", "para_r1": "probe_radius_1",
        "para_r2": "probe_radius_2", "para_r3": "probe_radius_3"}
START, END = 300, 900
TARGET = pathlib.Path(__file__).resolve().parents[1] / "chimol" / "plugins" / "labelling" / "dyes.cif"


def interpolate(wavelength, intensity, start=START, end=END):
    """The reference's ``Fluorophore._interpolate_spectrum``, in effect verbatim."""
    wl_min, wl_max = int(math.ceil(wavelength[0])), int(math.floor(wavelength[-1]))
    x_low = [] if wl_min <= start else np.linspace(start, wl_min, num=(wl_min - start), endpoint=False)
    x_high = [] if wl_max >= end else np.linspace(wl_max + 1, end, num=(end - wl_max), endpoint=True)
    x = np.concatenate((x_low, wavelength, x_high))
    y = np.concatenate((np.zeros(len(x_low)), intensity, np.zeros(len(x_high))))
    return interp1d(x, y, kind="cubic")(np.linspace(start, end, num=(end - start + 1), endpoint=True))


def _support(values: np.ndarray) -> slice:
    """The span of *values* that is not zero, so a spectrum is not 600 zeros long."""
    nz = np.flatnonzero(np.abs(values) > 0)
    return slice(0, 0) if nz.size == 0 else slice(int(nz[0]), int(nz[-1]) + 1)


def _text_field(numbers) -> str:
    """Numbers as a ``;`` text field, twelve to a line."""
    out = [" ".join(numbers[i:i + 12]) for i in range(0, len(numbers), 12)]
    return ";" + "\n".join(out) + "\n;"


def _q(text: str) -> str:
    return f"'{text}'" if (" " in text or not text) else text


def read(folder: pathlib.Path) -> list[dict]:
    dyes = []
    for fluo in sorted(folder.glob("*.fluo")):
        params = dict(row for row in csv.reader(fluo.read_text().splitlines()) if len(row) == 2)
        geometry, fallback = {}, []
        for key, field in KEYS.items():
            if key in params:
                geometry[field] = float(params[key])
            else:
                geometry[field] = FALLBACK[field]
                fallback.append(field)
        rows = list(csv.reader(fluo.with_suffix(".csv").read_text(encoding="utf-8-sig").splitlines()))[1:]
        wl = np.array([float(r[0]) for r in rows])
        col = lambda i: np.array([float(r[i]) if len(r) > i and r[i] else 0.0 for r in rows])  # noqa: E731
        dyes.append({"name": fluo.stem, "quantum_yield": float(params["QY"]),
                     "extinction_coefficient": float(params["EC"]), "geometry": geometry,
                     "fallback": fallback, "emission": interpolate(wl, col(1)),
                     "absorption": interpolate(wl, col(2))})
    return dyes


def write(dyes: list[dict], target: pathlib.Path = TARGET) -> str:
    wl = np.arange(START, END + 1)
    out = ["# The dye library: accessible-volume geometry, photophysics, spectra and",
           "# Forster radii, in flrCIF (IHM-FLR dictionary + MMFDB extension categories).",
           "# Written by tools/port_reference_dyes.py from the reference labelizer",
           "# (Gebhardt et al., Nat. Commun. 16, 3305, 2025; labelizer.org); spectra from FPbase",
           "# (https://www.fpbase.org, CC BY-SA 4.0).",
           "# _flr_FPS_AV_parameter.id is the probe_id: one parameter set per dye.",
           "data_chimol_dye_library", "",
           "loop_", "_flr_probe_list.probe_id", "_flr_probe_list.chromophore_name",
           "_flr_probe_list.reactive_probe_flag", "_flr_probe_list.probe_origin",
           "_flr_probe_list.probe_link_type", "_flr_probe_list.details"]
    for i, d in enumerate(dyes, 1):
        note = ("AV geometry measured" if not d["fallback"] else
                "AV geometry: AV default for " + ", ".join(d["fallback"]))
        out.append(f"{i} {d['name']} no extrinsic covalent {_q(note)}")
    out += ["", "loop_"] + [f"_flr_FPS_AV_parameter.{k}" for k in
                            ("id", "num_linker_atoms", "linker_length", "linker_width",
                             "probe_radius_1", "probe_radius_2", "probe_radius_3")]
    for i, d in enumerate(dyes, 1):
        g = d["geometry"]
        out.append(f"{i} . {g['linker_length']} {g['linker_width']} {g['probe_radius_1']} "
                   f"{g['probe_radius_2']} {g['probe_radius_3']}")
    out += ["", "loop_"] + [f"_mmfdb_probe_property.{k}" for k in
                            ("probe_id", "property_name", "property_value", "unit")]
    for i, d in enumerate(dyes, 1):
        out.append(f"{i} quantum_yield {d['quantum_yield']} .")
        out.append(f"{i} extinction_coefficient {d['extinction_coefficient']:.0f} M-1.cm-1")
    out += ["", "loop_"] + [f"_mmfdb_probe_spectrum.{k}" for k in
                            ("probe_id", "spectrum_type", "wavelength_unit", "intensity_unit",
                             "wavelengths", "intensity_values")]
    for i, d in enumerate(dyes, 1):
        for kind in ("emission", "absorption"):
            values = d[kind]
            s = _support(values)
            out.append(f"{i} {kind} nm normalized")
            out.append(_text_field([str(int(w)) for w in wl[s]]))
            out.append(_text_field([f"{v:.6g}" for v in values[s]]))
    out += ["", "loop_"] + [f"_flr_fret_forster_radius.{k}" for k in
                            ("id", "donor_probe_id", "acceptor_probe_id", "forster_radius",
                             "kappa_squared", "index_of_refraction")]
    k = 0
    for i, donor in enumerate(dyes, 1):
        for j, acceptor in enumerate(dyes, 1):
            r0 = forster_radius_from_spectra(wl, donor["emission"], donor["quantum_yield"],
                                             acceptor["absorption"], acceptor["extinction_coefficient"])
            if r0 > 0:
                k += 1
                out.append(f"{k} {i} {j} {r0:.1f} {KAPPA_SQUARED:.4f} {INDEX_OF_REFRACTION}")
    text = "\n".join(out) + "\n"
    target.write_text(text)
    return text


if __name__ == "__main__":
    folder = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else
                          "labelizer-backend/src_labelizer/labelizer/resources/fluorophores")
    dyes = read(folder.expanduser())
    write(dyes)
    print(f"{len(dyes)} dyes -> {TARGET} ({TARGET.stat().st_size // 1024} kB)")
