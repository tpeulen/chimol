"""Dye preset table for labelling.

A *dye* here is not an atomistic topology — it is the set of accessible-volume
parameters that describe how far and where the dye's linker can put the
fluorophore relative to its attachment atom. That is exactly what an fps.json
position carries (``linker_length``, ``linker_width``, ``radius1``/``2``/``3``,
``simulation_type``), so a preset is a shorthand for filling those fields. The
user picks a preset or types the dimensions by hand; both produce the same
position definition.

The table ships as ``dyes.cif`` beside this module: flrCIF, in the categories
MMFDB exports and imports (``_flr_probe_list``, ``_flr_FPS_AV_parameter``,
``_mmfdb_probe_property``, ``_mmfdb_probe_spectrum``,
``_flr_fret_forster_radius``), so the dye library is one file the database, the
viewer and the labelizer share -- a dye added to it is a dye everywhere, without
touching code. Beside the accessible-volume geometry it carries each dye's
quantum yield, extinction coefficient and spectra, and the Forster radius of
every pair (:func:`forster_radius`). The presets' parameters follow the fps.json
position field names -- see the IMP.bff ``fps_schema`` module. The library is
written by ``tools/port_reference_dyes.py`` from the reference labelizer
(labelizer.org), whose Forster radii it reproduces.
"""

from __future__ import annotations

import functools
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "DyePreset",
    "list_dyes",
    "get_dye",
    "dye_parameters",
    "preset_names",
    "parse_dye_spec",
    "registered_rotamer_libraries",
    "find_rotamer_library_for_dye",
    "find_av_preset_for_rotamer",
    "adapt_dye_model",
    "photophysics",
    "forster_radius",
    "forster_radius_from_spectra",
    "KAPPA_SQUARED",
    "INDEX_OF_REFRACTION",
]

#: The shipped library, beside this module.
_TABLE_PATH = Path(__file__).with_name("dyes.cif")

#: The orientation factor and refractive index the library's R0 assume (the reference's).
KAPPA_SQUARED = 0.666667
INDEX_OF_REFRACTION = 1.4


def registered_rotamer_libraries() -> list[str]:
    """Return names of rotamer libraries registered in IMP.bff, or [] if unavailable."""
    try:
        from .models import _ensure_imp_bff_data  # noqa: PLC0415

        _ensure_imp_bff_data()
        import IMP.bff as bff  # noqa: PLC0415

        reg_json = bff.probe_rotamer_library_registry()
        reg = json.loads(reg_json)
        return sorted(list(reg.keys()))
    except Exception:
        return []


#: The accessible-volume defaults: what an omitted AV parameter means here.
#:
#: They are IMP.bff's declaration (``IMP.bff.AV_DEFAULT_*``, FPS's first dye
#: preset and the 0.9 A grid FPS and Olga use for an AV1), restated because
#: chimol runs where IMP.bff is not importable (the browser); the guard test
#: ``tests/test_dye_library.py`` holds the two together. Owner, 2026-10-11:
#: "all use same defaults". ``allowed_sphere_radius`` is the allowed sphere
#: around the attachment atom, on by default (owner, 2026-10-12: "allowed
#: sphere radius must be enabled by default") at FPS's 2.25 A for the default
#: width; ``linker_initial_sphere`` is the same sphere in linker widths, FPS's
#: rule for a position of another width that declares none.
#: How the linker is routed is not restated here: a position without a
#: ``link_search`` takes ``IMP.bff.av_default_link_search()`` where the volume
#: is computed (``"fast"``, or what ``IMP_BFF_AV_LINK_SEARCH`` says).
#: ``radius_scale`` is the one factor IMP's united-atom radii are multiplied by
#: as the volume's obstacles, fitted to FPS's smaller Bondi radii (owner,
#: 2026-10-12: "use a single scale factor to match fps radii"; IMP.bff's
#: ``AV_DEFAULT_RADIUS_SCALE``). It reaches the structure door, which reads
#: IMP's radii; the file door reads element radii already near FPS's.
AV_DEFAULTS: dict[str, Any] = {
    "linker_length": 20.0,
    "linker_width": 4.5,
    "radius1": 3.5,
    "av3_radii": (5.0, 4.5, 1.5),
    "simulation_grid_resolution": 0.9,
    "linker_initial_sphere": 0.5,
    "allowed_sphere_radius": 2.25,
    "radius_scale": 0.84,
}


@dataclass
class DyePreset:
    """One named dye's accessible-volume parameters.

    Attributes
    ----------
    name : str
        The dye's name, the key in the preset table.
    linker_length : float
        Length of the flexible linker, in Angstrom.
    linker_width : float
        Width (diameter) of the linker, in Angstrom.
    radius1 : float
        First (primary) dye radius, in Angstrom.
    radius2 : float
        Second dye radius for an AV3 model; 0.0 for AV1.
    radius3 : float
        Third dye radius for an AV3 model; 0.0 for AV1.
    simulation_type : str
        ``"AV1"`` (one radius), ``"AV3"`` (three radii), ``"XYZ"`` or ``"ROTAMER"``.
    rotamer_library : str
        Rotamer library identifier or file path for ``"ROTAMER"``.
    """

    name: str
    linker_length: float = AV_DEFAULTS["linker_length"]
    linker_width: float = AV_DEFAULTS["linker_width"]
    radius1: float = AV_DEFAULTS["radius1"]
    radius2: float = 0.0
    radius3: float = 0.0
    simulation_type: str = "AV1"
    rotamer_library: str = ""
    #: The library's AV geometry fields that are the reference's defaults, not measured.
    assumed: tuple = ()

    def to_position_params(self) -> dict[str, Any]:
        """The preset as fps.json position fields.

        Returns
        -------
        dict
            Position parameters: ``linker_length``, ``linker_width``,
            ``radius1``/``2``/``3`` and ``simulation_type``, under the keys the
            fps.json schema and the AV backends read.
        """
        params = asdict(self, dict_factory=_drop_name)
        params.pop("assumed", None)
        if self.simulation_type == "ROTAMER":
            params["rotamer_library"] = self.rotamer_library or self.name
        return params


def _drop_name(pairs):
    """A dict of *pairs* without the ``name`` key.

    A ``dict_factory`` for :func:`dataclasses.asdict`: its return value is
    used *as* the result, so it must build the dict itself -- returning the
    filtered pair list made ``to_position_params`` a list, and every caller
    that filled a position with ``params.update(...)`` crashed on it.
    """
    return {k: v for k, v in pairs if k != "name"}


@functools.lru_cache(maxsize=4)
def _library(path: str, mtime: float) -> dict[str, dict[str, Any]]:
    """The library at *path*, per dye name: preset fields, photophysics, spectra, R0."""
    from ...io.cif_tables import read_cif_tables  # noqa: PLC0415

    tables = read_cif_tables(Path(path).read_text(encoding="utf-8", errors="replace"))
    by_id: dict[str, dict[str, Any]] = {}
    for row in tables.get("_flr_probe_list", []):
        details = row.get("details") or ""
        assumed = ()
        if "default for" in details:
            fields = (f.strip() for f in details.split("default for", 1)[1].split(","))
            assumed = tuple(f.replace("probe_radius_", "radius") for f in fields)
        by_id[row["probe_id"]] = {"name": row["chromophore_name"], "assumed": assumed}
    rename = {"probe_radius_1": "radius1", "probe_radius_2": "radius2", "probe_radius_3": "radius3"}
    for row in tables.get("_flr_FPS_AV_parameter", []):
        entry = by_id.get(row["id"])
        if entry is None:
            continue
        for key in ("linker_length", "linker_width", "probe_radius_1", "probe_radius_2",
                    "probe_radius_3"):
            if row.get(key) is not None:
                entry[rename.get(key, key)] = float(row[key])
        entry["simulation_type"] = "AV3" if entry.get("radius2") else "AV1"
    for row in tables.get("_mmfdb_probe_property", []):
        entry = by_id.get(row["probe_id"])
        if entry is not None and row.get("property_value") is not None:
            entry.setdefault("_photophysics", {})[row["property_name"]] = float(row["property_value"])
    for row in tables.get("_mmfdb_probe_spectrum", []):
        entry = by_id.get(row["probe_id"])
        if entry is not None:
            entry.setdefault("_spectra", {})[row["spectrum_type"]] = (
                np.array(row["wavelengths"].split(), dtype=float),
                np.array(row["intensity_values"].split(), dtype=float))
    names = {pid: e["name"] for pid, e in by_id.items()}
    for row in tables.get("_flr_fret_forster_radius", []):
        donor, acceptor = names.get(row.get("donor_probe_id")), names.get(row.get("acceptor_probe_id"))
        if donor and acceptor and row.get("forster_radius") is not None:
            by_id[row["donor_probe_id"]].setdefault("_r0", {})[acceptor] = float(row["forster_radius"])
    return {e["name"]: e for e in by_id.values()}


def _entries() -> dict[str, dict[str, Any]]:
    """The shipped library, never failing on a missing or broken file."""
    try:
        return _library(str(_TABLE_PATH), _TABLE_PATH.stat().st_mtime)
    except (OSError, ValueError, KeyError):
        return {}


def _load_table() -> dict[str, dict[str, Any]]:
    """The presets: per dye, the fields of a :class:`DyePreset`."""
    return {name: {k: v for k, v in e.items() if not k.startswith("_") and k != "name"}
            for name, e in _entries().items()}


def _canonical(name: str) -> str | None:
    """The library's spelling of *name*, matched ignoring case (``ATTO647N`` is ``Atto647N``)."""
    text = str(name).strip()
    entries = _entries()
    if text in entries:
        return text
    low = text.lower()
    return next((n for n in entries if n.lower() == low), None)


def photophysics(name: str) -> dict[str, Any] | None:
    """A dye's quantum yield, extinction coefficient and spectra, or ``None`` when unknown.

    Returns
    -------
    dict or None
        ``quantum_yield``, ``extinction_coefficient`` (M^-1 cm^-1), and
        ``emission`` / ``absorption`` as ``(wavelength_nm, intensity)`` arrays.
    """
    key = _canonical(name)
    if key is None:
        return None
    e = _entries()[key]
    out = dict(e.get("_photophysics", {}))
    out.update(e.get("_spectra", {}))
    return out


def forster_radius_from_spectra(wavelength, emission, quantum_yield, absorption, extinction,
                                kappa_squared: float = KAPPA_SQUARED,
                                index_of_refraction: float = INDEX_OF_REFRACTION) -> float:
    """R0 in Angstrom from a donor's emission and an acceptor's absorption on one grid.

    The reference labelizer's formula (``Fluorophore.calc_foerster_radius``):
    ``R0 = 0.2108 (QY_D kappa^2 n^-4 J)^(1/6)`` with the overlap
    ``J = sum(lambda^4 F_D(lambda) eps_A(lambda)) / sum(F_D)``, the acceptor's
    absorption scaled to its extinction coefficient, rounded to 0.1 A.
    """
    wl = np.asarray(wavelength, float)
    em = np.asarray(emission, float)
    total = float(np.sum(em))
    if total <= 0:
        return 0.0
    overlap = np.sum(np.power(wl, 4) * em * np.asarray(absorption, float) * float(extinction)) / total
    value = quantum_yield * kappa_squared / index_of_refraction ** 4 * overlap
    return round(0.2108 * float(value) ** (1.0 / 6.0), 1) if value > 0 else 0.0


def forster_radius(donor: str, acceptor: str) -> float | None:
    """R0 in Angstrom of a donor/acceptor pair from the library, ``None`` when either is unknown.

    The library's ``_flr_fret_forster_radius`` row when it has one, else computed
    from the two dyes' spectra (:func:`forster_radius_from_spectra`).
    """
    d, a = _canonical(donor), _canonical(acceptor)
    if d is None or a is None:
        return None
    stored = _entries()[d].get("_r0", {}).get(a)
    if stored is not None:
        return stored
    pd, pa = photophysics(d), photophysics(a)
    if not pd or not pa or "emission" not in pd or "absorption" not in pa:
        return None
    (wd, em), (wa, ab) = pd["emission"], pa["absorption"]
    lo, hi = int(min(wd.min(), wa.min())), int(max(wd.max(), wa.max()))
    grid = np.arange(lo, hi + 1, dtype=float)
    em_g = np.interp(grid, wd, em, left=0.0, right=0.0)
    ab_g = np.interp(grid, wa, ab, left=0.0, right=0.0)
    return forster_radius_from_spectra(grid, em_g, pd.get("quantum_yield", 0.0), ab_g,
                                       pa.get("extinction_coefficient", 0.0))


def list_dyes() -> list[DyePreset]:
    """Return every dye in the preset table, in file order.

    Returns
    -------
    list of DyePreset
    """
    return [
        DyePreset(name=name, **{k: v for k, v in params.items() if k != "name"})
        for name, params in _load_table().items()
        if isinstance(params, dict)
    ]


def preset_names() -> list[str]:
    """The names of the available dye presets."""
    return list(_load_table())


#: Canonical mappings between AV preset names and registered rotamer library names
_AV_TO_ROTAMER: dict[str, str] = {
    "alexa488": "AlexaFluor 488 C1R",
    "alexafluor488": "AlexaFluor 488 C1R",
    "alexa532": "AlexaFluor 532 C1R",
    "alexa568": "AlexaFluor 568 C1R",
    "alexa594": "AlexaFluor 594 C1R",
    "alexa647": "AlexaFluor 647 C2R",
    "atto488": "ATTO 488 C3R",
    "atto520": "ATTO 520 C2R",
    "atto610": "ATTO 610 C2R",
    "cy3": "Lumiprobe Cy3 C2R",
    "cy3b": "Lumiprobe Cy3b C2R",
    "cy5": "Lumiprobe Cy5 C2R",
    "cy5.5": "Lumiprobe Cy5.5 C2R",
    "cy7.5": "Lumiprobe Cy7.5 L1R",
}


def find_rotamer_library_for_dye(name: str) -> str | None:
    """Find a registered rotamer library corresponding to a dye preset or name."""
    text = str(name).strip()
    if not text:
        return None
    reg = registered_rotamer_libraries()
    for lib in reg:
        if text.lower() == lib.lower():
            return lib
    normalized = "".join(ch for ch in text.lower() if ch.isalnum())
    mapped = _AV_TO_ROTAMER.get(normalized)
    if mapped and (not reg or mapped in reg):
        return mapped
    for lib in reg:
        lib_clean = "".join(ch for ch in lib.lower() if ch.isalnum())
        if normalized in lib_clean or lib_clean in normalized:
            return lib
    return None


def find_av_preset_for_rotamer(name: str) -> str | None:
    """Find an AV dye preset name corresponding to a rotamer library."""
    text = str(name).strip()
    if not text:
        return None
    av_presets = list_dyes()
    for p in av_presets:
        if text.lower() == p.name.lower():
            return p.name
    for av_key, rot_name in _AV_TO_ROTAMER.items():
        if text.lower() == rot_name.lower():
            for p in av_presets:
                if (
                    p.name.lower() == av_key
                    or "".join(ch for ch in p.name.lower() if ch.isalnum()) == av_key
                ):
                    return p.name
    return None


def adapt_dye_model(spec: str, target_model: str) -> str:
    """Adapt a dye specification to the target model ('AV' or 'ROTAMER')."""
    target = target_model.strip().upper()
    spec = spec.strip()
    if not spec:
        return ""
    if target in ("ROTAMER", "ROT"):
        if spec.lower().startswith("rotamer"):
            return spec
        rot_lib = find_rotamer_library_for_dye(spec)
        if rot_lib:
            return f"rotamer '{rot_lib}'"
        return f"rotamer {spec}"
    clean = spec
    if clean.lower().startswith("rotamer"):
        clean = clean[7:].strip().strip("'\"")
    av_name = find_av_preset_for_rotamer(clean)
    if av_name:
        return av_name
    if get_dye(clean) is not None:
        return clean
    return clean


def get_dye(name: str, model: str | None = None) -> DyePreset | None:
    """Return one preset by name, or ``None`` when it is not in the table.

    Parameters
    ----------
    name : str
        A dye name.
    model : str, optional
        Target model ('AV' or 'ROTAMER'). If 'ROTAMER', resolves to a rotamer
        library preset.

    Returns
    -------
    DyePreset or None
    """
    text = str(name).strip()
    if not text:
        return None
    model_clean = (model or "").strip().upper()
    if model_clean in ("ROTAMER", "ROT"):
        rot_lib = find_rotamer_library_for_dye(text) or text
        return DyePreset(name=rot_lib, simulation_type="ROTAMER", rotamer_library=rot_lib)
    if model_clean in ("AV", "AV1", "AV3"):
        text = _canonical(text) or text
        params = _load_table().get(text)
        if isinstance(params, dict):
            return DyePreset(name=text, **{k: v for k, v in params.items() if k != "name"})
        av_name = find_av_preset_for_rotamer(text)
        if av_name:
            params = _load_table().get(av_name)
            if isinstance(params, dict):
                return DyePreset(name=av_name, **{k: v for k, v in params.items() if k != "name"})
        return None

    # Default (no explicit model): check AV preset table first
    text = _canonical(text) or text
    params = _load_table().get(text)
    if isinstance(params, dict):
        return DyePreset(name=text, **{k: v for k, v in params.items() if k != "name"})
    for lib in registered_rotamer_libraries():
        if text == lib or text.lower() == lib.lower():
            return DyePreset(name=lib, simulation_type="ROTAMER", rotamer_library=lib)
    return None


def dye_parameters(name: str, model: str | None = None) -> dict[str, Any] | None:
    """Return a preset's position parameters, or ``None`` for an unknown dye."""
    preset = get_dye(name, model=model)
    return preset.to_position_params() if preset is not None else None


#: Number of positional parameters each simulation type takes. The dye spec
#: grammar is a simulation type plus these, in this order -- so a future AV
#: model is just a new key here, and an old script keeps working unchanged.
_SPEC_PARAMETERS: dict[str, tuple[str, ...]] = {
    "AV1": ("linker_length", "linker_width", "radius1"),
    "AV3": ("linker_length", "linker_width", "radius1", "radius2", "radius3"),
    # explicit dye conformers, superposed and clash-filtered (see models.py)
    "ROTAMER": ("rotamer_library", "clash_distance"),
}
#: Positional parameters that are not numbers (a file path).
_TEXT_PARAMETERS = frozenset({"rotamer_library", "library", "anchor_atoms", "fluorophore_atom"})


def spec_parameters() -> dict[str, tuple[str, ...]]:
    """The positional grammar per dye model -- the shipped ones plus registered models."""
    out = dict(_SPEC_PARAMETERS)
    try:
        from .models import DYE_MODELS  # noqa: PLC0415

        for name, model in DYE_MODELS.items():
            out.setdefault(name, tuple(model.parameters))
    except Exception:  # noqa: BLE001 - the table stands on its own
        pass
    return out


def parse_dye_spec(spec: str, model: str | None = None) -> dict[str, Any]:
    """Parse a dye specification into fps.json position parameters.

    The grammar is deliberately general, so a future dye model slots in
    without a command-layer change. A spec is one of:

    * a **preset name** from the dye table, e.g. ``"Cy5"``;
    * a **simulation type plus numbers**, e.g. ``"AV1 20 0.5 3.5"``;
    * a **keyword list**, e.g. ``"linker_length=20 radius1=3.5"``;
    * a model switch keyword, e.g. ``"Cy5 model=rotamer"`` or ``"Alexa488 model=av"``.

    Parameters
    ----------
    spec : str
        The dye specification, case-insensitive on the simulation type.
    model : str, optional
        Target model ('AV' or 'ROTAMER'). Defaults to 'AV' unless the spec
        indicates a rotamer library.

    Returns
    -------
    dict
        Position parameters.
    """
    text = (spec or "").strip()
    if not text:
        raise ValueError("an empty dye specification")

    preset = get_dye(text, model=model)
    if preset is not None:
        return preset.to_position_params()

    # Whitespace separates tokens; a comma does too, except inside a
    # ``name=a,b,c`` keyword (``anchor_atoms=SG,CB,CA``), where it lists.
    # Quotes (e.g. 'AlexaFluor 488 C1R') are preserved by shlex; a backslash is part of a
    # Windows path and escapes nothing.
    import shlex
    lexer = shlex.shlex(text, posix=True, punctuation_chars=False)
    lexer.whitespace_split, lexer.escape, lexer.commenters = True, "", ""
    try:
        raw_tokens = list(lexer)
    except ValueError:
        raw_tokens = text.split()

    tokens: list[str] = []
    for raw in raw_tokens:
        if "=" in raw:
            tokens.append(raw)
        else:
            tokens.extend(t for t in raw.split(",") if t)

    kw_model = None
    remaining_tokens = []
    for token in tokens:
        if "=" in token:
            k, _, v = token.partition("=")
            if k.strip().lower() in ("model", "mode"):
                kw_model = v.strip()
                continue
        remaining_tokens.append(token)
    tokens = remaining_tokens
    effective_model = (kw_model or model or "").strip().upper()

    clean_text = " ".join(tokens)
    if clean_text:
        preset = get_dye(clean_text, model=effective_model)
        if preset is not None:
            return preset.to_position_params()

    params: dict[str, Any] = {}
    grammar = spec_parameters()
    first = tokens[0].upper() if tokens else ""

    if first in grammar:
        field_order = grammar[first]
        numbers = [t for t in tokens[1:] if "=" not in t]
        keywords = [t for t in tokens[1:] if "=" in t]
        if first == "ROTAMER" and len(numbers) > len(field_order):
            try:
                clash_dist = float(numbers[-1])
                lib_name = " ".join(numbers[:-1])
                numbers = [lib_name, str(clash_dist)]
            except ValueError:
                lib_name = " ".join(numbers)
                numbers = [lib_name]
        if len(numbers) > len(field_order):
            raise ValueError(
                f"{first} takes at most {len(field_order)} parameters, "
                f"got {len(numbers)}"
            )
        params["simulation_type"] = first
        for name, token in zip(field_order, numbers):
            params[name] = token if name in _TEXT_PARAMETERS else _as_float(token, name)
        rest = keywords
    elif effective_model in ("ROTAMER", "ROT"):
        params["simulation_type"] = "ROTAMER"
        numbers = [t for t in tokens if "=" not in t]
        keywords = [t for t in tokens if "=" in t]
        if numbers:
            clash_dist = None
            if len(numbers) > 1:
                try:
                    clash_dist = float(numbers[-1])
                    raw_lib = " ".join(numbers[:-1])
                except ValueError:
                    raw_lib = " ".join(numbers)
            else:
                raw_lib = numbers[0]
            rot_lib = find_rotamer_library_for_dye(raw_lib) or raw_lib
            params["rotamer_library"] = rot_lib
            if clash_dist is not None:
                params["clash_distance"] = clash_dist
        rest = keywords
    else:
        params["simulation_type"] = "AV1"
        rest = tokens

    for token in rest:
        if "=" not in token:
            raise ValueError(
                f"unexpected dye parameter {token!r} "
                f"(expected name=value, or numbers after {params.get('simulation_type')})"
            )
        name, _, value = token.partition("=")
        name = name.strip()
        if not name:
            raise ValueError(f"empty dye parameter name in {token!r}")
        if name.lower() in ("model", "mode"):
            val_up = str(value).strip().upper()
            if val_up in ("ROTAMER", "ROT"):
                params["simulation_type"] = "ROTAMER"
            elif val_up in ("AV", "AV1"):
                params["simulation_type"] = "AV1"
            elif val_up == "AV3":
                params["simulation_type"] = "AV3"
            continue
        params[name] = _keyword_value(value, name)

    params["simulation_type"] = str(params["simulation_type"]).upper()
    if not any(k in params for k in grammar.get(params["simulation_type"], ())):
        raise ValueError(f"no parameters given for {params['simulation_type']}")
    return params


def _as_float(token: str, name: str) -> float:
    try:
        return float(token)
    except (TypeError, ValueError):
        raise ValueError(f"dye parameter {name}={token!r} is not a number") from None


def _keyword_value(token: str, name: str):
    """A ``name=value`` token's value: numeric where it reads as one."""
    try:
        return float(token)
    except (TypeError, ValueError):
        return token
