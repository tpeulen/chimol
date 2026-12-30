#!/usr/bin/env python3
"""Build the shipped demo material for the large-data demos.

Run from the repo root::

    python tools/build_demo_material.py npc
    python tools/build_demo_material.py cryoet

* ``npc`` -- one Nup96 NPC SMLM cloud and its LocMoFit model, from the Ries
  lab tutorial bundle (`$CHIMOL_SMLM_TUTORIAL`, the data
  behind "Maximum-likelihood model fitting for quantitative analysis of SMLM
  data", Nat. Methods 20:139, 2023): the most populated source pore becomes
  ``npc.smlm.pto`` with measured precision in its sidecar and an explicitly
  narrower visualization kernel. ``npc_model.pdb`` is an illustrative dual-ring
  starting configuration, NOT a fitted/integrative model. The native density
  demo uses tools/build_npc_average_inputs.py instead.
* ``cryoet`` -- a real CC0 cryo-electron tomogram (EMD-82614, the in-vitro
  D13 "Twister" assembly from vaccinia virus), downloaded once, binned to a
  demo-size ``cryoet.tomo.pto`` with the full mip ladder. The script is the
  provenance record: which entry, which binning, and where it came from.
"""
from __future__ import annotations

import os
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DEMO_DIR = ROOT / "chimol" / "data" / "demos"
TUTORIAL_ZIP = Path(os.environ.get("CHIMOL_SMLM_TUTORIAL", "tutorials_data.zip"))
NPC_IHM_ACCESSION = "PDBDEV_00000010"
NPC_IHM_URL = "https://pdb-ihm.org/cif/pdbdev_00000010.cif"

#: The tomogram entry the cryoET demo ships (EMDB, CC0).
EMD_ID = "82614"
EMD_URL = (f"https://files.rcsb.org/pub/emdb/structures/EMD-{EMD_ID}/"
           f"map/emd_{EMD_ID}.map.gz")
DOWNLOAD = Path("/var/folders/cl/txwq_hq52rl_t0f9xjk3g5c00000gn/T/opencode/"
                f"emdb/emd_{EMD_ID}.map.gz")
#: Bin the 1024x1024x512 float32 tomogram by this for the shipped demo.
BIN = 4


def build_npc() -> None:
    import numpy as np

    from chimol.io.smlm_formats import read_smap_mat
    from chimol.render.chm import build_smlm

    if not TUTORIAL_ZIP.exists():
        raise SystemExit(f"tutorial bundle not found: {TUTORIAL_ZIP}")
    # scratch outside the shipped data dir: the zip packs data/demos whole,
    # and 20 MB of .mat intermediates have no business on a page
    import tempfile

    extract = Path(tempfile.gettempdir()) / "chimol_demo_build"
    extract.mkdir(exist_ok=True)
    with zipfile.ZipFile(TUTORIAL_ZIP) as bundle:
        name = "U2OS_Nup96_BG-AF647_demo_sml.mat"
        if not (extract / name).exists():
            bundle.extract(name, extract)

    table = read_smap_mat(extract / name)
    xyz = table.xyz_nm
    # This file contains starting parameters, not fitted results. Its radius
    # is used only for the illustrative model; never select measured rows by it.
    import csv
    import io

    with zipfile.ZipFile(TUTORIAL_ZIP) as bundle:
        fit_text = bundle.read("dualRing_model1_fitPar.csv").decode()
    radius = None
    for row in csv.reader(io.StringIO(fit_text), delimiter="\t"):
        if row and row[0].strip() == "radius":
            radius = float(row[1])
    if radius is None:
        raise SystemExit("no radius in dualRing_model1_fitPar.csv")

    finite = np.isfinite(xyz).all(axis=1)
    # The table covers a whole cell of pores, and `sitenumbers` names them.
    # The demo is the pore with the most localizations, and that pore's
    # centre becomes the origin of everything shipped.
    sites = np.asarray(table.columns.get("sitenumbers", []), dtype=float)
    if len(sites) == len(xyz):
        values, counts = np.unique(sites[finite & (sites > 0)], return_counts=True)
        best = values[np.argmax(counts)]
        keep = finite & (sites == best)
    else:                                            # pragma: no cover
        keep = finite
    # SMAP's site assignment retains low-precision fits for analysis. A few
    # 50-120 nm xy uncertainties are wider than the 53.7 nm pore radius and
    # cover the whole viewport when drawn honestly as Gaussians. Keep the
    # standard high-quality localization band for the visual example; the
    # source table and general converter remain unfiltered.
    keep &= np.isfinite(table.sigma_xy_nm).all(axis=1)
    keep &= np.max(table.sigma_xy_nm, axis=1) <= 20.0
    pore = xyz[keep]
    centre = np.median(pore, axis=0)
    pore = pore - centre

    # Every measured row passing this source-site/precision gate is retained.
    # No model radius, axial window, or fitted position selects observations.
    names = sorted(k for k, v in table.columns.items()
                   if isinstance(v, np.ndarray))[:8]
    n = len(pore)
    identity = np.zeros(n, dtype=[(name, "<f8") for name in names])
    for column in names:
        values = np.asarray(table.columns[column])
        if len(values) == len(keep):
            identity[column] = values[keep]
    rgba = np.tile([[0.95, 0.75, 0.20, 1.0]], (n, 1))
    # The uncertainty remains in the identity sidecar above. Drawing 10-20 nm
    # uncertainty ellipses literally on a 53.7 nm pore merges the entire pore
    # into one yellow sheet; localization images conventionally use a narrow
    # display kernel to show the measured positions. The measured uncertainty stays
    # in the identity sidecar; this is only the display footprint.
    display_sigma_xy = np.clip(table.sigma_xy_nm[keep], 0.75, 1.25)
    display_sigma_z = (
        None if table.sigma_z_nm is None
        else np.clip(table.sigma_z_nm[keep], 0.75, 1.5)
    )
    out = build_smlm(
        pore, display_sigma_xy, rgba, DEMO_DIR / "npc",
        sigma_z=display_sigma_z,
        opacity=table.brightness[keep],
        identity=identity, source="Ries lab Nup96 tutorial (S-BIAD563)",
        units="nm", min_sigma=0.75,
    )
    print(f"built {out}")

    # Illustrative starting model: radius 53.7 nm is configured, not fitted.
    # Ring planes are a histogram visualization heuristic, not a likelihood fit
    # or an independently deposited integrative model. Use the native SMLM
    # workflow for structural scoring and rotation-aware particle averaging.
    # The recentered pore from the first half: ring planes from its z
    # histogram (two peaks, one per ring), points around the origin.
    centre_xy = np.zeros(2)
    r = np.linalg.norm(pore[:, :2] - centre_xy, axis=1)
    ring = pore[(r > radius - 10.0) & (r < radius + 10.0)]
    if len(ring) < 40:
        ring = pore                                   # pragma: no cover
    hist, edges = np.histogram(ring[:, 2], bins=90)
    # smooth, then take the two tallest peaks that are a ring-separation
    # apart -- Nup96's two rings sit 30-120 nm apart on the nuclear envelope
    smooth = np.convolve(hist, np.ones(5) / 5.0, mode="same")
    order = np.argsort(smooth)[::-1]
    peaks: list[float] = []
    for index in order:
        candidate = float(edges[min(int(index), len(edges) - 1)])
        if all(abs(candidate - other) >= 30.0 for other in peaks):
            peaks.append(candidate)
        if len(peaks) == 2:
            break
    peaks.sort()
    if len(peaks) < 2 or not 30.0 <= peaks[1] - peaks[0] <= 120.0:
        middle = float(np.median(ring[:, 2]))
        upper = ring[ring[:, 2] > middle]
        lower = ring[ring[:, 2] <= middle]
        peaks = [float(np.median(lower[:, 2])),
                 float(np.median(upper[:, 2]))]

    lines = []
    serial = 1
    for ring_index, z in enumerate(peaks):
        chain = chr(ord("A") + ring_index)
        for step in range(32):
            angle = 2.0 * np.pi * step / 32.0
            x = centre_xy[0] + radius * np.cos(angle)
            y = centre_xy[1] + radius * np.sin(angle)
            # Columns per the PDB spec: 13-16 atom name (" CA "), 17 altLoc blank,
            # 18-20 resName, 22 chain, 23-26 resSeq, 31-54 xyz.
            prefix = f"ATOM  {serial:5d}  CA  GLY {chain}   1    "
            assert len(prefix) == 30, len(prefix)
            assert prefix[16] == " " and prefix[12:16] == " CA ", repr(prefix)
            lines.append(prefix
                         + f"{x * 10.0:8.3f}{y * 10.0:8.3f}{z * 10.0:8.3f}")
            serial += 1
    pdb = DEMO_DIR / "npc_model.pdb"
    pdb.write_text("\n".join(lines) + "\n")
    print(f"built {pdb} ({serial - 1} points: two rings at z="
          f"{peaks[0]:.0f}/{peaks[1]:.0f} nm, radius {radius:.1f} nm)")

    # The deposited integrative spoke, frozen after the authoritative IHM
    # parse. A live browser fetch of the 5.8 MB CIF took 34 seconds and the
    # pure-Python tokenizer blocked Chrome's main thread; the 324 KB snapshot
    # retains every bead, radius, chain and molecule label and loads through
    # the same StructurePayload seam as the live entry.
    ihm_source = extract / f"{NPC_IHM_ACCESSION.lower()}.cif"
    if not ihm_source.is_file():
        import urllib.request

        ihm_source.write_bytes(urllib.request.urlopen(NPC_IHM_URL, timeout=60).read())
    from chimol.io.ihm_snapshot import write_ihm_snapshot
    from chimol.io.structure import _parse_ihm_spheres_fast

    ihm_payload = _parse_ihm_spheres_fast(ihm_source)
    snapshot = write_ihm_snapshot(
        ihm_payload, DEMO_DIR / "npc_ihm_spoke",
        accession=NPC_IHM_ACCESSION, source=NPC_IHM_URL,
    )
    print(f"built {snapshot} ({len(ihm_payload.coords)} beads)")


def build_cryoet() -> None:
    import gzip

    from chimol.io.mrc import MrcGrid
    from chimol.render.vol import build_volume

    source = DOWNLOAD
    if not source.exists():
        import urllib.request

        print(f"downloading {EMD_URL} ...")
        source.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(EMD_URL, source)
    raw = source.with_suffix("")                      # keep the .gz on disk
    if not raw.exists():
        print("inflating ...")
        with gzip.open(source, "rb") as handle:
            raw.write_bytes(handle.read())

    class Binned:
        """A bin-4 view of the tomogram: the Grid contract over windows."""

        def __init__(self, grid, binning):
            self.grid = grid
            self.binning = binning
            self.shape = tuple(-(-n // binning) for n in grid.shape)
            self.origin = grid.origin
            self.step = grid.step * binning
            self.name = f"EMD-{EMD_ID} bin{binning}"

        def read_region(self, origin, size, step):
            # read the covered window at full resolution and box-average
            b = self.binning
            full = []
            for axis in range(3):
                begin = int(origin[axis]) * b
                stop = min((int(origin[axis]) + int(size[axis])
                            * int(step[axis])) * b, self.grid.shape[axis])
                full.append(slice(begin, max(begin + b, stop)))
            window = self.grid.read_region(
                (full[0].start, full[1].start, full[2].start),
                (full[0].stop - full[0].start,
                 full[1].stop - full[1].start,
                 full[2].stop - full[2].start), (1, 1, 1))
            cut = [window.shape[a] - window.shape[a] % b for a in range(3)]
            core = window[:cut[0], :cut[1], :cut[2]]
            return core.reshape(cut[0] // b, b, cut[1] // b, b, cut[2] // b,
                                b).mean(axis=(1, 3, 5))

        def sample_stats(self, max_voxels=4_000_000):
            return self.grid.sample_stats(max_voxels)

    with MrcGrid(raw) as grid:
        print(f"tomogram {grid.shape} at {grid.step[0]:.2f} A/voxel")
        binned = Binned(grid, BIN)
        # **Smooth, as every tomography viewer shows it.** A cryo-ET
        # reconstruction is noise around a faint lattice: the deposited
        # statistics are mean 184, std 4.5, and the D13 honeycomb lives in
        # the tail above ~+2 sigma. Rendered raw it is single-voxel
        # speckle; a 1.2-voxel gaussian (≈26 A at bin 4, against a ~100 A
        # lattice period) is what 3dmod and ChimeraX effectively draw.
        import numpy as np

        from scipy import ndimage

        shape = binned.shape
        materialized = np.empty(shape, dtype=np.float32)
        TILE_S = 64
        for i in range(0, shape[0], TILE_S):
            for j in range(0, shape[1], TILE_S):
                for k in range(0, shape[2], TILE_S):
                    materialized[i:i + TILE_S, j:j + TILE_S, k:k + TILE_S] = \
                        binned.read_region((i, j, k),
                                           (min(TILE_S, shape[0] - i),
                                            min(TILE_S, shape[1] - j),
                                            min(TILE_S, shape[2] - k)),
                                           (1, 1, 1))
        smoothed = ndimage.gaussian_filter(materialized, sigma=1.5)
        del materialized
        # **Contrast stretch**: clip the noise floor and the hot-pixel
        # ceiling, then rescale to [0, 255]. The deposited map runs 0-255
        # but 99% of voxels sit within 184±4.5; without this the LUT's
        # normalised domain is dominated by empty dynamic range and the
        # lattice is squeezed into a few texels of the transfer function.
        mu = float(smoothed.mean())
        sd = float(smoothed.std())
        clo, chi = mu - 5.0 * sd, mu + 8.0 * sd
        smoothed = np.clip((smoothed - clo) / max(chi - clo, 1e-6), 0.0, 1.0)
        smoothed = (smoothed * 255.0).astype(np.float32)

        from chimol.core.model.volume import VolumeGrid

        grid_s = VolumeGrid.from_array(
            smoothed, origin=tuple(binned.origin), step=tuple(binned.step),
            name=f"EMD-{EMD_ID} bin{BIN} smoothed")
        out = build_volume(grid_s, DEMO_DIR / "cryoet",
                           source=f"EMD-{EMD_ID} bin{BIN} gaussian 1.5 contrast",
                           units="A")
    print(f"built {out}")


def main() -> None:
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("npc", "all"):
        build_npc()
    if which in ("cryoet", "all"):
        build_cryoet()


if __name__ == "__main__":
    main()
