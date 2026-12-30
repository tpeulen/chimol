# SMLM scoring and 3D particle averaging

Select **Demo → NPC (six-component 3D SMLM averages + human integrative scaffold)**, or type:

```text
demo npc_integrative
```

The six independently colored surfaces show measured Nup96, ELYS, Nup133,
Nup62, Nup153 and WGA localizations. WGA is a stain, not an individual protein.
Nup96 is gold; ELYS purple, Nup133 green, Nup62 cyan, Nup153 magenta and WGA orange.
The gray structure is the complete deposited human 7R5J integrative scaffold,
assembled with its deposited operators. The map measures Nup96 labels; it does
not measure all proteins in the scaffold. The experimental positions are never
replaced by model coordinates or repeated to manufacture eightfold symmetry.

The ordinary **Density** window opens with the scene. Drag the histogram marker
to change the contour. Its row controls adjust visibility, color and alpha;
surface, mesh and solid buttons switch the cryo-EM-style display. Contouring
runs in the background, so the marker responds immediately and the new mesh
lands on a subsequent frame. The object list toggles the structure and density
independently. `density_panel on` reopens the controls.

Each map has its own histogram, contour, color and opacity row; changing one
does not change the others. Initial contour thresholds are display choices,
not localization selection or geometric fits. Densities normalize separately,
so their brightness does **not** measure relative protein abundance. Type
`smlm_npc nup96` for the single-component view.

## Paired multi-component reconstruction

Only each acquisition's Nup96 reference chooses its full rigid particle poses.
The same poses are transferred by source site ID to the paired target; target
coordinates and their measured rotated covariance are preserved without target
fitting or radius cropping. Independent partner acquisitions share this reference
frame, not a simultaneous six-color particle. One cell per partner is used here,
not all three cells/sites from the paper.

| Label | Selected paired pores | Target localizations |
|---|---:|---:|
| Nup96 tutorial reference | 94 | 12,676 |
| ELYS | 759 | 255,380 |
| Nup133 | 481 | 41,097 |
| Nup153 | 439 | 178,052 |
| WGA | 499 | 21,576 |
| Nup62 | 411 | 386,476 |

The Nup62 small CSV duplicates the reference channel; its larger CSV includes
unassigned colors. Neither is recolored as a pure Nup62 measurement. Instead,
the demo extracts actual raw channel 2 (Nup96) and channel 1 (Nup62) from the
same saved MAT, preserving their original shared ROI namespace, coordinates and
precision. Those raw blinks are not the temporally grouped paper CSV, so this is
not an exact Figure 4 reproduction. First-use IO downloads complete selected
HDF5 field ranges (about 500 MB, capped at 600 MB), not the whole 2.7 GB MAT;
optional `h5py` and `curl` are needed only for that preparation. The final export
is SHA256-verified. Sources, maps, half maps and per-site pose reports stay cached.

## Recompute or select particles

With a BFF build containing the SMLM API:

```text
smlm_average npc_localizations.smlm.npz, my_average, , npc_human_scaffold.ihm.npz
smlm_average npc_localizations.smlm.npz, selected_average, 626 627 629, npc_human_scaffold.ihm.npz
```

Omit the reference to create a PCA-initialized average that retains each
particle's in-plane angle. With a reference, BFF performs coarse angular search
and full 6D likelihood refinement; arbitrary emitter models can be supplied as
a `model_points` array. The NPC preset restricts angular search to the reference
model's equivalent 45-degree interval. The general command searches a full
circle. There is no scale fitting or radial crop toward a desired model radius.

Maps and particle half maps are written as MRC, with JSON provenance beside
them. The report names every accepted source pore, count, rigid transform,
fit score and stopping condition. The default applies 5 nm lateral and 30 nm
axial measured-precision limits, then a minimum of 80 localizations per pore.
No visualization blur is substituted for measurement uncertainty.

The input `.smlm.npz` contract is `coords` and `sigmas` (N×3), `weights`,
`particle_ids`, and JSON `__meta__` declaring `dimensions: 3` and
`units: angstrom`. Source row/acquisition identity is retained. A 2D x/y-only
archive is rejected for measured 3D reconstruction. The existing ShareLoc
Xenopus WGA example is 2D and stays a separate experimental demo.

## Method and reference data

[Wu et al., LocMoFit, Nature Methods (2023)](https://www.nature.com/articles/s41592-022-01676-z)
is the method reference. The tutorial associated with that work supplies 37,129
measured 3D localizations and 99 populated source pore groups. The shipped data
archive records original coordinates, measured per-axis precision, site IDs,
source rows, acquisition columns and SHA256 provenance. Its setup files contain
starting model parameters, not saved fitted poses.

The reconstruction is reference-assisted. Modeled terminal proxies do not
include the SNAP tag/linker positions; the registration uses an explicit 5 nm
intrinsic blur. Half maps contain disjoint particles conditional on that fixed
reference; they are not advertised as a de novo gold-standard resolution estimate.
The full paper data are [BioImage Archive S-BIAD563](https://www.ebi.ac.uk/biostudies/bioimages/studies/S-BIAD563).
The independently deposited structural context is [7R5J assembly 1](https://www.rcsb.org/structure/7R5J).

Computation lives in IMP.bff C++: balanced spatial trees, uncertainty-weighted
Gaussian overlap, forward observation likelihood, rigid fitting, covariance
rotation and map accumulation. ChiMOL handles files and display. Source
preparation is reproducible with `tools/build_npc_average_inputs.py`; the
average is reproducible through `chimol.plugins.smlm.average.compute_average`.
The bulk maps and source snapshots stay in the demo cache; a fresh checkout
downloads the public tutorial/structural source and generates them on first use.
This requires a BFF build containing the new native SMLM API.

The plugin itself loads without IMP. Input dimensionality/units are checked
before backend loading; requesting a valid computation without BFF reports
the missing native dependency. The small legacy single-pore fixture retains
all 600 rows passing its source-site/precision gate and a separate visualization
kernel. Its dual-ring PDB is an illustrative starting configuration, not a
fitted integrative model; it never selects experimental rows by model radius.
