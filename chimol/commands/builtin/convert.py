"""The ``convert`` command: community formats in, ``.pto`` containers out.

The viewer reads containers and nothing else (the "keep chimol independent"
ruling): SMAP/picasso/ThunderSTORM tables, MRC tomograms, OME-TIFF stacks and
IMOD models all enter through here, where the readers in :mod:`chimol.io`
meet the builders in :mod:`chimol.render`. The command layer is where those
two may meet -- a converter needs both, and only ``commands`` may import both.

Outputs, by what the input turns out to be:

* a localization table -> ``<name>.smlm.pto`` (gaussian leaves, nm -> A);
* an MRC/OME-TIFF volume -> ``<name>.tomo.pto`` (tiles + mip ladder);
* an IMOD model -> ``<name>.pdb`` (one chain per object, its scattered
  points and contour points as atoms), because a model drawn over a
  tomogram is structure, not data, and structure is what a PDB is for.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from chimol.i18n import tr

from ..base import BaseCmd
from ..registry import command
from ...io.imod import read_imod_model
from ...io.smlm_formats import read_smlm_table

_VOLUME_SUFFIXES = (".mrc", ".map", ".ccp4", ".rec", ".tif", ".tiff",
                    ".ome.tiff", ".v3draw", ".raw", ".stack", ".lsm",
                    ".nrrd", ".h5", ".hdf5")
_SMLM_SUFFIXES = (".csv", ".mat", ".h5", ".hdf5", ".smlm")


def _h5_is_a_volume(path: Path) -> bool:
    """``.h5`` is both picasso localizations and HDF volumes; ask the file.

    picasso files carry an ``/locs`` group; a volume file's biggest dense
    array is 3-5 D. The suffix alone routed every ``.h5`` to the SMLM
    reader, which met a PetaKit volume with "not a picasso file" (WP10).
    """
    try:
        import h5py                                   # noqa: PLC0415
    except ImportError:
        return False
    try:
        with h5py.File(path, "r") as handle:
            if "locs" in handle:
                return False
            dense = []

            def _visit(_name, value):
                if hasattr(value, "shape") and getattr(value, "dtype",
                                                        None) \
                        and value.dtype.kind in "iuf" and 3 <= value.ndim \
                        <= 5:
                    dense.append(value.shape)

            handle.visititems(_visit)
            return bool(dense)
    except OSError:
        return False


def convert_smlm(source: Path, destination: Path, *, min_sigma_nm: float = 8.0,
                 levels: int | None = None) -> Path:
    """A localization table -> ``.smlm.pto`` (see `render.chm.build_smlm`)."""
    from ...render.chm import build_smlm

    table = read_smlm_table(source)
    identity = None
    if table.columns:
        n = len(table.xyz_nm)
        names = sorted(table.columns)[:8]
        identity = np.zeros(n, dtype=[(name, "<f8") for name in names])
        for name in names:
            identity[name] = np.asarray(table.columns[name])[:n]
    rgba = np.tile([[0.95, 0.75, 0.20, 1.0]], (len(table.xyz_nm), 1))
    return build_smlm(
        table.xyz_nm, table.sigma_xy_nm, rgba, destination,
        sigma_z=table.sigma_z_nm, opacity=table.brightness,
        identity=identity, source=str(source), units="nm",
        min_sigma=min_sigma_nm, levels=levels,
    )


def _finish_multi(grids, n_channels, source, destination, levels, units):
    """Build one container from the (channel, timepoint) grids; close them."""
    from ...render.vol import build_volume_multi

    names = [str(c) for c in range(n_channels)]
    try:
        return build_volume_multi(
            grids, names, destination, levels=levels,
            source=str(source), units=units)
    finally:
        for grid in grids.values():
            close = getattr(grid, "close", None)
            if callable(close):
                close()


def convert_volume(source: Path, destination: Path, *, levels=None,
                   channels: int = 0, times: int = 0) -> Path:
    """A volume source -> ``.tomo.pto`` (tiles + mips, channels + time).

    A TIFF-family source (including Zeiss LSM) carries its own channel/time
    axes; a Vaa3D raw stack (``.v3draw``/``.raw``/``.stack``) carries
    channels and timepoints in its header; an NRRD carries optional
    channels; an HDF5 volume's trailing axes are channels then time. Every
    (channel, timepoint) lands in ONE container -- the
    converter loops the axes it finds. ``channels``/``times`` cap the loop
    (0 = everything the file has). MRC-family sources are a single channel
    and timepoint, the case every older caller was.
    """
    from ...render.vol import build_volume_multi

    suffix = "".join(source.suffixes[-2:]).lower() or source.suffix.lower()
    units = "A"
    lower = source.suffix.lower()
    if lower in (".v3draw", ".raw", ".stack"):
        from ...io.v3draw import V3drawGrid, v3draw_layout

        _shape, n_channels, n_t, _dtype, _header = v3draw_layout(source)
        if channels:
            n_channels = min(n_channels, int(channels))
        if times:
            n_t = min(n_t, int(times))
        grids = {f"{c}:{t}": V3drawGrid(source, channel=c, time=t)
                 for c in range(n_channels) for t in range(n_t)}
        return _finish_multi(grids, n_channels, source, destination, levels,
                             units)
    if lower == ".nrrd":
        from ...io.nrrd import NrrdGrid

        probe = NrrdGrid(source)
        n_channels = probe._n_channels
        probe.close()
        if channels:
            n_channels = min(n_channels, int(channels))
        grids = {f"{c}:0": NrrdGrid(source, channel=c)
                 for c in range(n_channels)}
        return _finish_multi(grids, n_channels, source, destination, levels,
                             units)
    if lower in (".h5", ".hdf5"):
        from ...io.h5vol import H5VolumeGrid, h5_volume_layout

        _shape, n_channels, n_t, _name = h5_volume_layout(source)
        if channels:
            n_channels = min(n_channels, int(channels))
        if times:
            n_t = min(n_t, int(times))
        grids = {f"{c}:{t}": H5VolumeGrid(source, channel=c, time=t)
                 for c in range(n_channels) for t in range(n_t)}
        return _finish_multi(grids, n_channels, source, destination, levels,
                             units)
    if suffix.endswith((".tif", ".tiff", ".lsm")) or source.suffix.lower() \
            in (".tif", ".tiff", ".lsm"):
        from ...io.ome import read_tiff_volume, tiff_series_layout

        axes, shape = tiff_series_layout(source)
        n_channels = shape[axes.index("C")] if "C" in axes else 1
        n_times = shape[axes.index("T")] if "T" in axes else 1
        if channels:
            n_channels = min(n_channels, int(channels))
        if times:
            n_times = min(n_times, int(times))
        grids = {}
        for c in range(n_channels):
            for t in range(n_times):
                grids[f"{c}:{t}"] = read_tiff_volume(
                    source, channel=c, time=t)
        return _finish_multi(grids, n_channels, source, destination, levels,
                             units)
    from ...io.registry import read_map_source

    grid = read_map_source(source)   # windowed; never materialised whole
    try:
        return build_volume_multi(
            {"0:0": grid}, ["0"], destination, levels=levels,
            source=str(source), units=units)
    finally:
        close = getattr(grid, "close", None)
        if callable(close):
            close()


def convert_imod(source: Path, destination: Path) -> Path:
    """An IMOD model -> PDB: one chain per object, points as atoms."""
    model = read_imod_model(source)
    lines = []
    serial = 1
    factor = (model.angstroms_per_pixel or 1.0)
    for index, obj in enumerate(model.objects):
        chain = chr(ord("A") + (index % 26))
        r_number = (index % 999) + 1
        for contour in obj.contours:
            world = contour.points * factor
            for (x, y, z) in world:
                lines.append(
                    f"ATOM  {serial:5d} CA  GLY {chain}{r_number:4d}    "
                    f"{x:8.3f}{y:8.3f}{z:8.3f}")
                serial += 1
    destination = destination.with_suffix(".pdb")
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return destination


class ConvertMixin(BaseCmd):
    """``convert <input>, <output>`` -- the door community formats come in."""

    @command("convert")
    def _convert(self, source, destination="", *, min_sigma: float = 8.0,
                 levels: int | None = None) -> str:
        """Convert a community-format file into chimol's streaming formats.

        Parameters
        ----------
        source : str
            The file to convert: an SMLM table (SMAP ``_sml.csv``/``_sml.mat``,
            picasso HDF5, ThunderSTORM CSV), an MRC/CCP4/``.rec`` tomogram,
            an OME-TIFF or Zeiss LSM stack, a Vaa3D raw stack
            (``.v3draw``/``.raw``/``.stack``), an NRRD volume, an HDF5
            volume, or an IMOD ``.mod`` model.
        destination : str
            Where to write; the input's name with the right profile suffix
            when omitted.
        min_sigma : float
            The rendering gaussian floor, in **nm** (picasso's "min blur").
        levels : int
            How many LOD levels to build; the builder's default when omitted.
        """
        source = Path(source).expanduser()
        if not source.exists():
            return tr("convert: no such file: {source}").format(source=source)
        suffix = source.suffix.lower()
        joined = "".join(source.suffixes[-2:]).lower()
        destination = (Path(destination).expanduser()
                       if destination else source.with_suffix(""))

        try:
            if source.name.lower().endswith(".mod"):
                out = convert_imod(source, destination)
                return tr("converted {source} -> {target}").format(source=source.name, target=out.name)
            if suffix in _SMLM_SUFFIXES or source.name.lower().endswith(
                    "_sml.csv"):
                if suffix in (".h5", ".hdf5") and _h5_is_a_volume(source):
                    # An HDF5 volume, not a picasso table: the same suffix
                    # carries both (WP10).
                    out = convert_volume(source, destination, levels=levels)
                    return tr("converted {source} -> {target}").format(source=source.name, target=out.name)
                out = convert_smlm(source, destination,
                                   min_sigma_nm=float(min_sigma),
                                   levels=levels)
                table_n = " (see the log)"
                return tr("converted {source} -> {target}").format(source=source.name, target=out.name)
            if suffix in _VOLUME_SUFFIXES or joined.endswith(
                    (".ome.tif", ".ome.tiff")):
                out = convert_volume(source, destination,
                                     levels=levels)
                return tr("converted {source} -> {target}").format(source=source.name, target=out.name)
        except ValueError as error:
            return tr("convert: {error}").format(error=error)
        return tr("convert: do not know what {name} is; give it a "
                  "known suffix or convert it to SMAP/picasso/MRC first").format(name=source.name)
