"""ShareLoc `.smlm` files: a zip of binary localization tables + a manifest.

The ShareLoc.XYZ platform (imodpasteur) deposits datasets in this format --
a ZIP holding `manifest.json` plus one binary file per localization table,
each row a fixed stride of typed columns (frame uint32, x/y/z float32 in
nanometres, ...). The manifest declares the column names, dtypes and units,
so the reader is a table-walker over whatever columns a dataset carries.

Read with :func:`read_smlm_file` (the entry `io/smlm_formats.py` dispatches
to), which turns the first table into a
:class:`~chimol.io.smlm_formats.SmlmTable`. Units come from the manifest's
per-column `units` ("nm" for the default table format); a table without
units is assumed to be nanometres and refused only when the columns are
missing entirely.
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np


def _column_map(headers, dtypes, units):
    """Map the columns a table carries, by ShareLoc's canonical names."""
    lut = {
        "frame": "frame", "frame-n": "frame",
        "x": "x", "x-nm": "x", "x [nm]": "x",
        "y": "y", "y-nm": "y", "y [nm]": "y",
        "z": "z", "z-nm": "z", "z [nm]": "z",
        "photons": "photons", "raw-patch": None, "patch": None,
        "sigma": "sigma", "sigma-x": "sigma_x", "sigma-y": "sigma_y",
        "sx": "sigma_x", "sy": "sigma_y",
        "uncertainty": "uncertainty",
        "uncertainty_x": "uncertainty", "uncertaintyy": "uncertainty_y",
        "amplitude": "amplitude", "offset": "offset", "bg": "bg",
    }
    out = {}
    for index, name in enumerate(headers):
        key = lut.get(str(name).strip().lower(), None)
        if key is not None:
            out[key] = (index, str(dtypes[index]).lower())
    return out


def read_smlm_archive(path, *, table: int = 0, table_name: str = ""):
    """Read a `.smlm` zip: ``dict`` of the first table's columns.

    ``table``/``table_name`` pick among several tables (multi-channel or
    tiled datasets store one binary file each). Returns a dict of column
    name -> numpy array, exactly what
    :func:`~chimol.io.smlm_formats` wrappers feed on.
    """
    path = Path(path)
    with zipfile.ZipFile(path) as archive:
        manifest = json.loads(archive.read("manifest.json").decode("utf-8"))
        formats = manifest.get("formats", {})
        table_format = None
        for spec in formats.values():
            if spec.get("type") == "table" and spec.get("mode") == "binary":
                table_format = spec
                break
        if table_format is None:
            raise ValueError(f"{path.name}: no binary table in the manifest")

        files = manifest.get("files") or []
        tables = [f for f in files
                  if str(f.get("format", "")).startswith("smlm-table")
                  or f.get("type") == "table"]
        if table_name:
            tables = [f for f in tables if f.get("name") == table_name]
        if not tables:
            raise ValueError(f"{path.name}: no localization tables listed")
        chosen = tables[min(int(table), len(tables) - 1)]

        # The table's bytes: `source` when the manifest names one, otherwise
        # the file entry's own `name` (the shipped datasets write
        # ``smlm.bin`` beside the manifest).
        source = str(chosen.get("source") or chosen.get("name") or "").lstrip("./")
        raw = archive.read(source)

        columns = int(table_format["columns"])
        headers = list(table_format["headers"])
        dtypes = list(table_format["dtype"])
        units = list(table_format.get("units", []))
        rows = len(raw) // (columns * 4)          # all default dtypes are 4B
        flat = np.frombuffer(raw[: rows * columns * 4], dtype="<f4")
        table = flat.reshape(rows, columns)

        mapping = _column_map(headers, dtypes, units)
        out = {}
        for key, (index, _dtype) in mapping.items():
            column = table[:, index]
            if key == "frame":
                column = column.astype(np.int64)
            out[key] = column
        # per-table metadata the caller may want (units, sample, ...)
        meta = {k: v for k, v in chosen.items() if k not in ("source",)}
        meta.setdefault("units", units)
        out["__meta__"] = meta
        out["__name__"] = str(chosen.get("name") or path.stem)
        return out


__all__ = ["read_smlm_archive"]
