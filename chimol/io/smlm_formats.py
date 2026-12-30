"""SMLM localization tables read from every common format, into one shape.

The viewer speaks one currency -- a :class:`SmlmTable` of world (nm)
coordinates, per-axis precisions, photon-informed brightness and a frame
number -- and this module is where the formats stop mattering:

* **SMAP** (the Ries lab's platform): ``_sml.csv`` exports
  (``xnm, ynm, znm, frame, locprecnm, locprecznm, phot, ...``) and
  ``_sml.mat`` sessions (read with the dependency-free
  :mod:`~chimol.io.mat5`).
* **picasso** HDF5 (``x, y`` in camera pixels + ``lpx, lpy, lpz``,
  ``photons``, with the pixel size in a ``.yaml`` beside the file).
* **ThunderSTORM** CSV, whose columns carry their units in the header
  (``"x [nm]"``), and which localizes in nm or pixels per its settings.

Precision columns become per-axis sigma (picasso's rule: the localization
precision *is* the sigma of the rendering gaussian), and a missing precision
falls back to a fraction of the median nearest-neighbour spacing so the
cloud still renders honestly. Photon counts become brightness through a
square-root (shot-noise limited) mapping.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from .mat5 import read_mat5
from .smlm_file import read_smlm_archive


@dataclass
class SmlmTable:
    """Localizations in nanometres, ready for `chimol.render.chm.build_smlm`."""

    xyz_nm: np.ndarray               # (n, 3); z = 0 for 2-D data
    sigma_xy_nm: np.ndarray          # (n, 2)
    sigma_z_nm: Optional[np.ndarray]  # None for 2-D data
    brightness: np.ndarray           # 0..1
    frame: np.ndarray                # int
    name: str = ""
    #: Free-form per-column extras (photons, background, site numbers...),
    #  carried to the container's identity sidecars by the converter.
    columns: dict = field(default_factory=dict)

    @property
    def is_3d(self) -> bool:
        return self.sigma_z_nm is not None


def _photons_to_brightness(photons: np.ndarray) -> np.ndarray:
    """Shot-noise brightness: sqrt of the photon count, normalised.

    Brightness is relative, and the square root is the honest curve -- a
    spot's *intensity* uncertainty goes as 1/sqrt(N), so the visual weight
    that carries information goes as sqrt(N). A plain max() normalisation
    would let one hot bead flatten every dim one to black.
    """
    values = np.asarray(photons, dtype=np.float64)
    finite = values[np.isfinite(values) & (values > 0)]
    if finite.size == 0:
        return np.full(values.shape, 0.65)
    top = float(np.quantile(finite, 0.999))
    scaled = np.sqrt(np.clip(values, 0.0, None)) / np.sqrt(max(top, 1e-9))
    return np.clip(scaled * 0.9 + 0.1, 0.05, 1.0)


def _fallback_sigma(xyz: np.ndarray, fraction: float = 0.25) -> np.ndarray:
    """A spacing-derived sigma for tables without a precision column.

    The median nearest-neighbour distance of a localization cloud is its
    localization scale to within a factor; a quarter of it is where a
    rendering gaussian wants to be (picasso's "min blur" default is the same
    order).
    """
    sample = xyz if len(xyz) <= 20_000 else xyz[:: len(xyz) // 20_000]
    tree_span = np.ptp(sample, axis=0)
    grid = np.maximum(tree_span / 256.0, 1e-6)
    keys = np.floor(sample / grid).astype(np.int64)
    _, inverse, counts = np.unique(keys, axis=0, return_inverse=True,
                                   return_counts=True)
    density = counts[inverse]
    spacing = np.median(1.0 / np.sqrt(np.maximum(density, 1))) * grid.mean()
    return np.full(len(xyz), max(spacing * fraction, 1e-3))


def _column(table: dict, *names):
    """The first of ``names`` a table holds, case-insensitively."""
    lowered = {str(k).strip().lower(): v for k, v in table.items()}
    for name in names:
        hit = lowered.get(name.lower())
        if hit is not None:
            return np.asarray(hit, dtype=np.float64).ravel()
    return None


def _finish(x_nm, y_nm, z_nm, sxy, sz, photons, frame, columns,
            name) -> SmlmTable:
    xyz = np.column_stack([x_nm, y_nm, z_nm if z_nm is not None
                           else np.zeros_like(x_nm)])
    if sxy is None:
        sxy = np.tile(_fallback_sigma(xyz)[:, None], (1, 2))
    else:
        sxy = np.broadcast_to(np.asarray(sxy, dtype=np.float64), (len(xyz), 2)
                              ).copy() if np.ndim(sxy) == 1 else np.asarray(
            sxy, dtype=np.float64)
    brightness = (_photons_to_brightness(photons) if photons is not None
                  else np.full(len(x_nm), 0.65))
    frame = (np.asarray(frame, dtype=np.int64).ravel() if frame is not None
             else np.zeros(len(x_nm), dtype=np.int64))
    return SmlmTable(xyz_nm=xyz, sigma_xy_nm=sxy,
                     sigma_z_nm=None if z_nm is None else np.asarray(sz),
                     brightness=brightness, frame=frame, name=name,
                     columns=columns)


# --------------------------------------------------------------------------- #
# SMAP
# --------------------------------------------------------------------------- #
def read_smap_csv(path) -> SmlmTable:
    """A SMAP ``_sml.csv`` export (nm columns throughout)."""
    import csv

    path = Path(path)
    with open(path, newline="", encoding="utf-8", errors="replace") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    table = {key: [] for key in (reader.fieldnames or [])}
    for row in rows:
        for key, value in row.items():
            if key is None:
                continue
            table.setdefault(key, []).append(value)
    numeric = {}
    for key, values in table.items():
        try:
            numeric[key] = np.asarray(values, dtype=np.float64)
        except ValueError:
            continue                                    # a text column
    x = _column(numeric, "xnm", "x_nm", "x")
    y = _column(numeric, "ynm", "y_nm", "y")
    if x is None or y is None:
        raise ValueError(f"{path.name} has no xnm/ynm columns")
    lp = _column(numeric, "locprecnm", "locprec_nm", "lpx")
    lp2 = _column(numeric, "locprecnm2", "locprec_nm2", "lpy")
    sxy = None
    if lp is not None and lp2 is not None:
        sxy = np.column_stack([lp, lp2])
    elif lp is not None:
        sxy = np.tile(lp[:, None], (1, 2))
    return _finish(
        x, y, _column(numeric, "znm", "z_nm", "z"), sxy,
        _column(numeric, "locprecznm", "locprec_z_nm", "lpz"),
        _column(numeric, "phot", "photons"), _column(numeric, "frame"),
        numeric, path.stem)


def read_smap_mat(path) -> SmlmTable:
    """A SMAP ``_sml.mat`` session: ``saveloc.loc`` holds the table."""
    path = Path(path)
    variables = read_mat5(path)
    saveloc = variables.get("saveloc")
    table = None
    if isinstance(saveloc, dict):
        loc = saveloc.get("loc")
        table = loc if isinstance(loc, dict) else None
    if table is None:
        raise ValueError(
            f"{path.name} does not carry a saveloc.loc localization table")
    x = _column(table, "xnm", "x_nm")
    y = _column(table, "ynm", "y_nm")
    if x is None or y is None:
        raise ValueError(f"{path.name}: saveloc.loc has no xnm/ynm")
    z = _column(table, "znm", "z_nm")
    lp = _column(table, "locprecnm", "locprec_nm")
    lp2 = _column(table, "xnmerr")
    lp3 = _column(table, "ynmerr")
    sxy = None
    if lp is not None:
        sxy = np.column_stack([lp, lp if lp2 is None else lp2])
    elif lp2 is not None and lp3 is not None:
        sxy = np.column_stack([lp2, lp3])
    return _finish(
        x, y, z, sxy,
        _column(table, "locprecznm", "locprec_z_nm", "znmerr"),
        _column(table, "phot", "photons"), _column(table, "frame"),
        {k: v.ravel() for k, v in table.items()
         if isinstance(v, np.ndarray) and v.ndim in (1, 2)
         and min(v.shape) == 1},
        path.stem)


# --------------------------------------------------------------------------- #
# picasso
# --------------------------------------------------------------------------- #
def read_picasso(path, pixel_size_nm: Optional[float] = None) -> SmlmTable:
    """A picasso HDF5 localization file, with its ``.yaml`` read if present.

    picasso stores camera-pixel coordinates and precisions; the pixel size
    comes from the ``.yaml`` beside the file (``Microscope`` ->
    ``PixelSize``, in nm) unless given explicitly.
    """
    try:
        import h5py                                   # noqa: PLC0415
    except ImportError as error:
        raise ValueError(
            "reading picasso HDF5 needs h5py (pip install h5py)") from error
    path = Path(path)
    if pixel_size_nm is None:
        pixel_size_nm = _picasso_pixel_size(path)
    with h5py.File(path, "r") as handle:
        table = {key: np.asarray(value)
                 for key, value in handle.items()}
    x = _column(table, "x")
    y = _column(table, "y")
    if x is None or y is None:
        raise ValueError(f"{path.name} has no x/y datasets")
    z = _column(table, "z")
    sxy = None
    lpx, lpy = _column(table, "lpx"), _column(table, "lpy")
    if lpx is not None:
        sxy = np.column_stack([lpx, lpx if lpy is None else lpy])
    lpz = _column(table, "lpz")
    if z is not None and lpz is None:
        lpz = np.full(len(z), 2.0 * max(np.median(lpx) if lpx is not None
                                        else 1.0, 1.0))
    return _finish(
        x * pixel_size_nm, y * pixel_size_nm,
        z * pixel_size_nm if z is not None else None,
        sxy * pixel_size_nm if sxy is not None else None,
        lpz * pixel_size_nm if (lpz is not None and z is not None) else None,
        _column(table, "photons"), _column(table, "frame"),
        table, path.stem)


def _picasso_pixel_size(path: Path) -> float:
    """The pixel size from a picasso ``.yaml``, in nm; 100 nm if absent."""
    for suffix in (".yaml", ".yml"):
        side = path.with_suffix(suffix)
        if not side.exists():
            side = Path(str(path) + suffix)
        if side.exists():
            text = side.read_text(encoding="utf-8", errors="replace")
            # Minimal YAML of the one key we need; the file is written by
            # yaml.safe_dump and never nests before this key.
            import re

            hit = re.search(r"(?m)^\s*PixelSize:\s*([0-9.eE+-]+)", text)
            if hit:
                return float(hit.group(1))
    return 100.0


# --------------------------------------------------------------------------- #
# ThunderSTORM
# --------------------------------------------------------------------------- #
def read_thunderstorm(path) -> SmlmTable:
    """A ThunderSTORM CSV, whose headers carry their units.

    ``x [nm]`` / ``x0 [nm]`` columns are used as-is; pixel columns are scaled
    by the camera's pixel size when the file says one, and precisions come
    from ``sigma [nm]`` (the fitted gaussian width) or ``uncertainty [nm]``.
    """
    import csv

    path = Path(path)
    with open(path, newline="", encoding="utf-8", errors="replace") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    fields = list(reader.fieldnames or [])

    def units_of(name: str) -> str:
        if "[" not in name or "]" not in name:
            return ""
        return name[name.index("[") + 1:name.index("]")].strip().lower()

    def pick(stems) -> tuple:
        for field in fields:
            base = field.split("[")[0].strip().lower()
            if base in stems:
                return field
        return None

    column_bytes = {key: [row[key] for row in rows] for key in fields}
    numeric = {}
    for key, values in column_bytes.items():
        try:
            numeric[key] = np.asarray(values, dtype=np.float64)
        except ValueError:
            continue

    x_field, y_field = pick({"x", "x0"}), pick({"y", "y0"})
    if x_field is None or y_field is None:
        raise ValueError(f"{path.name} has no x/y columns")
    unit = units_of(x_field) or "nm"
    scale = {"nm": 1.0, "um": 1000.0, "µm": 1000.0,
             "pixel": 100.0, "px": 100.0}.get(unit)
    if scale is None:
        raise ValueError(f"{path.name}: unknown unit {unit!r} on {x_field!r}")

    sigma = pick({"sigma", "uncertainty", "precision"})
    sxy = (np.column_stack([numeric[sigma], numeric[sigma]])
           if sigma is not None else None)
    z = pick({"z", "z0"})
    return _finish(
        numeric[x_field] * scale, numeric[y_field] * scale,
        numeric[z] * scale if z is not None else None,
        sxy * scale if sxy is not None else None, None,
        _column({k.strip(): v for k, v in numeric.items()}, "photons",
                "intensity", "magnitude"),
        pick({"frame"}) and numeric[pick({"frame"})],
        numeric, path.stem)


def read_shareloc(path) -> "SmlmTable":
    """A ShareLoc `.smlm` archive (zip of binary tables + manifest)."""
    path = Path(path)
    table = read_smlm_archive(path)
    meta = table.pop("__meta__", {})
    name = table.pop("__name__", path.stem)
    x = table.get("x")
    y = table.get("y")
    if x is None or y is None:
        raise ValueError(f"{path.name}: the table has no x/y columns")
    z = table.get("z")
    sigma_x = table.get("sigma_x") or table.get("sigma") or table.get("uncertainty")
    sigma_y = table.get("sigma_y") or sigma_x
    sxy = None
    if sigma_x is not None:
        sxy = np.column_stack([sigma_x, sigma_x if sigma_y is None else sigma_y])
    return _finish(
        np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64),
        np.asarray(z, dtype=np.float64) if z is not None else None,
        sxy, None,
        table.get("photons"), table.get("frame"),
        {k: np.asarray(v) for k, v in table.items()
         if isinstance(v, np.ndarray)},
        name or path.stem)


#: The reader registry the converter dispatches on: (predicate, reader).
SMLM_READERS = (
    (lambda p: str(p).lower().endswith(("_sml.mat", ".mat")),
     lambda p: read_smap_mat(p)),
    (lambda p: str(p).lower().endswith(".smlm"),
     lambda p: read_shareloc(p)),
    (lambda p: str(p).lower().endswith(".h5") or str(p).lower().endswith(
        ".hdf5"), lambda p: read_picasso(p)),
    (lambda p: str(p).lower().endswith(".csv"),
     lambda p: (read_thunderstorm(p)
                if "x [nm]" in Path(p).read_text(errors="ignore", encoding="utf-8")[:4096]
                or "x0 [nm]" in Path(p).read_text(errors="ignore", encoding="utf-8")[:4096]
                else read_smap_csv(p))),
)


def read_smlm_table(path, **kwargs) -> SmlmTable:
    """Any supported SMLM table, by suffix and content."""
    path = Path(path)
    for knows, read in SMLM_READERS:
        if knows(path):
            return read(path, **kwargs)
    raise ValueError(f"{path.name} is not a recognized SMLM table format")


__all__ = [
    "SmlmTable",
    "read_shareloc",
    "read_smlm_table",
    "read_smap_csv",
    "read_smap_mat",
    "read_picasso",
    "read_thunderstorm",
]
