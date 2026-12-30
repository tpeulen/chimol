"""``DYE_MODELS``: how a dye's positions are computed -- AV1, AV3, and rotamer libraries.

The accessible-volume models (AV1: one sphere on a flexible linker; AV3: three
radii) come from the FPS tradition and are what the ``IMP.bff``/LabelLib
backends compute. A **rotamer library** is the other tradition: an ensemble
of explicit dye+linker conformers, each superposed onto the attachment
residue and kept if it does not clash with the protein; the fluorophore
positions of the surviving conformers *are* the distribution (what MtsslWizard
and the FRETraj/FPS "dye rotamer" work do).

Both live behind one door: :func:`compute_positions` reads
``params["simulation_type"]`` and dispatches to the registered
:class:`DyeModel`. A plugin (or a drop-in) can register another with
:func:`register_model`. The result is always an
:class:`~chimol.plugins.labelling.av.AccessibleVolume`, so everything
downstream -- the object, the mean-position bead, the distances, fps.json --
is the same.

Rotamer libraries: a multi-MODEL PDB of the dye and its linker (one MODEL per
conformer), plus three **anchor atom names** that also exist on the labelled
residue (``anchor_atoms``, e.g. ``SG CB CA`` for a cysteine-maleimide dye)
and the **fluorophore atom** whose position is the dye's (``fluorophore_atom``;
by default the conformer's centroid of atoms not in the anchor triad). Every
conformer is superposed by its anchor triad onto the residue's, clashes with
the protein's heavy atoms are rejected (``clash_distance``, 3.0 A), and the
weights are the library's per-MODEL ``weight`` (from a ``REMARK weight``
line) or uniform.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

logger = logging.getLogger(__name__)


def _grid_step(params: dict) -> float:
    """The position's grid, or the AV default grid where it declares none."""
    from .dyes import AV_DEFAULTS  # noqa: PLC0415

    default = AV_DEFAULTS["simulation_grid_resolution"]
    return float(params.get("simulation_grid_resolution", default) or default)

__all__ = [
    "DYE_MODELS", "DyeModel", "RotamerLibrary", "compute_positions", "load_rotamer_library",
    "register_model", "rotamer_positions", "_ensure_imp_bff_data",
]


def _ensure_imp_bff_data() -> None:
    """Ensure IMP_BFF_DATA is populated with common cache/repo locations if not set."""
    if os.environ.get("IMP_BFF_DATA"):
        return
    candidates = [
        Path.home() / "Library" / "Caches" / "imp.bff",
        Path.home() / ".cache" / "imp.bff",
        Path(__file__).resolve().parents[4] / "imp.bff" / "data",
    ]
    found = [str(p) for p in candidates if p.is_dir() and (p / "rotamer_library").exists()]
    if found:
        os.environ["IMP_BFF_DATA"] = ":".join(found)


@dataclass(frozen=True)
class DyeModel:
    """One way of turning a labelling position into a distribution of dye positions."""

    name: str
    #: The positional parameters ``parse_dye_spec`` fills in order.
    parameters: tuple[str, ...]
    #: ``compute(pdb_path, params) -> AccessibleVolume``.
    compute: Callable[[str, dict], Any]
    doc: str = ""
    owner: str = "core"


DYE_MODELS: dict[str, DyeModel] = {}


def register_model(model: DyeModel) -> bool:
    key = model.name.upper()
    if key in DYE_MODELS:
        return False
    DYE_MODELS[key] = model
    return True


def unregister_models(owner: str) -> None:
    for key in [k for k, m in DYE_MODELS.items() if m.owner == owner]:
        del DYE_MODELS[key]


def model_names() -> list[str]:
    return list(DYE_MODELS)


def compute_positions(pdb_path: str, params: dict) -> Any:
    """Dispatch on ``params["simulation_type"]`` to the registered model."""
    kind = str(params.get("simulation_type", "AV1")).upper()
    model = DYE_MODELS.get(kind)
    if model is None:
        raise ValueError(f"unknown dye model {kind!r}; one of {', '.join(DYE_MODELS)}")
    return model.compute(pdb_path, params)


# --------------------------------------------------------------------------- #
# Rotamer libraries
# --------------------------------------------------------------------------- #
@dataclass
class RotamerLibrary:
    """Conformers of a dye+linker: ``(n_conformers, n_atoms, 3)`` coordinates and their atom names."""

    atom_names: list[str]
    coords: np.ndarray                     # (n_conformers, n_atoms, 3)
    weights: np.ndarray                    # (n_conformers,)
    elements: list[str] = field(default_factory=list)
    source: str = ""

    @property
    def n_conformers(self) -> int:
        return int(self.coords.shape[0])

    def index_of(self, atom_name: str) -> int:
        try:
            return self.atom_names.index(atom_name)
        except ValueError:
            raise ValueError(f"the rotamer library has no atom {atom_name!r} (it has {', '.join(self.atom_names)})") from None


def load_rotamer_library(path: str | Path) -> RotamerLibrary:
    """Read a rotamer library from a multi-MODEL PDB, a .drot / .drot.pto, or an IMP.bff library."""
    path_str = str(path).strip()
    path_obj = Path(path_str).expanduser()

    # 1. If it's a .drot / .drot.pto or registered library in IMP.bff
    if path_str.endswith((".drot", ".drot.pto")) or not path_obj.is_file():
        _ensure_imp_bff_data()
        try:
            import IMP.bff as bff  # noqa: PLC0415

            if path_obj.is_file():
                lib = bff.read_probe_rotamer_drot(str(path_obj))
            else:
                locator = bff.resolve_probe_rotamer_library_path(path_str)
                lib = bff.read_probe_rotamer_drot(locator)
            names = list(lib.atom_names)
            elements = list(getattr(lib, "elements", [])) or [n[:1].upper() for n in names]
            return RotamerLibrary(
                atom_names=names,
                coords=lib.coords,
                weights=np.asarray(lib.weights, dtype=float),
                elements=elements,
                source=path_str,
            )
        except Exception:
            if not path_obj.is_file():
                raise FileNotFoundError(f"no rotamer library at {path}") from None

    if not path_obj.is_file():
        raise FileNotFoundError(f"no rotamer library at {path}")

    # 2. Multi-MODEL PDB
    models: list[list[tuple[str, str, np.ndarray]]] = []
    weights: list[float] = []
    current: list[tuple[str, str, np.ndarray]] = []
    weight = 1.0
    for line in path_obj.read_text(errors="replace", encoding="utf-8").splitlines():
        rec = line[:6].strip()
        if rec == "MODEL":
            current, weight = [], 1.0
        elif rec == "ENDMDL":
            models.append(current)
            weights.append(weight)
            current = []
        elif rec == "REMARK" and "weight" in line.lower():
            try:
                weight = float(line.lower().split("weight", 1)[1].split()[0])
            except (ValueError, IndexError):
                pass
        elif rec in ("ATOM", "HETATM"):
            name = line[12:16].strip()
            element = (line[76:78].strip() or name[:1]).upper()
            xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])
            current.append((name, element, xyz))
    if current:
        models.append(current)
        weights.append(weight)
    if not models:
        raise ValueError(f"{path_obj.name}: no conformers (no ATOM records)")
    names = [n for n, _e, _x in models[0]]
    for i, model in enumerate(models):
        if [n for n, _e, _x in model] != names:
            raise ValueError(f"{path_obj.name}: MODEL {i + 1} does not have the same atoms as MODEL 1")
    coords = np.stack([np.stack([x for _n, _e, x in model]) for model in models]).astype(float)
    return RotamerLibrary(atom_names=names, coords=coords, weights=np.asarray(weights, dtype=float),
                          elements=[e for _n, e, _x in models[0]], source=str(path_obj))


def _kabsch(moving: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rotation and translation taking *moving* (n,3) onto *target* (n,3), least squares."""
    mc, tc = moving.mean(axis=0), target.mean(axis=0)
    h = (moving - mc).T @ (target - tc)
    u, _s, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    r = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return r, tc - mc @ r.T


def rotamer_positions(
    protein_xyz: np.ndarray,
    protein_names: np.ndarray,
    residue_mask: np.ndarray,
    library: RotamerLibrary,
    anchor_atoms: tuple[str, str, str],
    *,
    fluorophore_atom: str = "",
    clash_distance: float = 3.0,
    return_placed_coords: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Place every conformer on the residue's anchor triad; keep those that do not clash.

    Returns ``(fluorophore_positions (k,3), weights (k,), kept_indices (k,))``
    or with ``placed_coords (k, n_atoms, 3)`` if ``return_placed_coords=True``.
    """
    protein_xyz = np.asarray(protein_xyz, dtype=float)
    names = np.asarray(protein_names, dtype=str)
    residue_mask = np.asarray(residue_mask, dtype=bool)
    target = []
    for atom in anchor_atoms:
        hits = np.where(residue_mask & (np.char.strip(names) == atom))[0]
        if not len(hits):
            raise ValueError(f"the residue has no {atom!r} atom to anchor the dye on")
        target.append(protein_xyz[hits[0]])
    target = np.stack(target)
    anchors = [library.index_of(a) for a in anchor_atoms]
    others = protein_xyz[~residue_mask]              # the residue's own atoms are replaced by the dye
    dye_atoms = [i for i in range(len(library.atom_names)) if i not in anchors]
    if fluorophore_atom:
        fluor = [library.index_of(fluorophore_atom)]
    else:
        fluor = dye_atoms or anchors
    kept, positions, weights, placed_list = [], [], [], []
    for c in range(library.n_conformers):
        conf = library.coords[c]
        r, t = _kabsch(conf[anchors], target)
        placed = conf @ r.T + t
        body = placed[dye_atoms] if dye_atoms else placed
        if len(others) and len(body):
            # nearest protein atom per dye atom; a clash rejects the conformer
            d2 = ((body[:, None, :] - others[None, :, :]) ** 2).sum(axis=2)
            if d2.min() < clash_distance ** 2:
                continue
        kept.append(c)
        positions.append(placed[fluor].mean(axis=0))
        weights.append(float(library.weights[c]))
        if return_placed_coords:
            placed_list.append(placed)
    if not kept:
        empty_pos, empty_w, empty_k = np.zeros((0, 3)), np.zeros(0), np.zeros(0, dtype=int)
        if return_placed_coords:
            return empty_pos, empty_w, empty_k, np.zeros((0, len(library.atom_names), 3), dtype=float)
        return empty_pos, empty_w, empty_k
    pos_arr = np.stack(positions)
    w_arr = np.asarray(weights)
    k_arr = np.asarray(kept)
    if return_placed_coords:
        return pos_arr, w_arr, k_arr, np.stack(placed_list)
    return pos_arr, w_arr, k_arr


def _read_pdb_atoms(path: str):
    """Heavy atoms of the first model of a PDB: ``(xyz (n,3), names (n,), chains (n,), resseq (n,), resn (n,))``."""
    from .av import first_model_lines  # noqa: PLC0415

    xyz, names, chains, resseq, resn = [], [], [], [], []
    for line in first_model_lines(Path(path).read_text(errors="replace", encoding="utf-8").splitlines()):
        if line[:6].strip() not in ("ATOM", "HETATM"):
            continue
        element = (line[76:78].strip() or line[12:14].strip()).upper()
        if element == "H":
            continue
        xyz.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
        names.append(line[12:16].strip())
        chains.append(line[21].strip())
        try:
            resseq.append(int(line[22:26]))
        except ValueError:
            resseq.append(0)
        resn.append(line[17:20].strip())
    return (np.asarray(xyz, dtype=float), np.asarray(names), np.asarray(chains), np.asarray(resseq), np.asarray(resn))


def _compute_rotamer(pdb_path: str, params: dict):
    """The rotamer model behind :func:`compute_positions`."""
    from .av import AccessibleVolume  # noqa: PLC0415

    library_spec = str(params.get("rotamer_library") or params.get("library") or "").strip()
    if not library_spec:
        raise ValueError("the rotamer model needs rotamer_library=<name, .drot, or multi-MODEL pdb>")

    # 1. Try IMP.bff first if available and library_spec is not an explicit multi-MODEL .pdb file
    if not library_spec.lower().endswith(".pdb"):
        _ensure_imp_bff_data()
        try:
            import IMP.bff as bff  # noqa: PLC0415

            chain = str(params.get("chain_identifier", "") or "")
            number = int(params.get("residue_seq_number", 0))
            if not chain:
                xyz, names, chains, resseq, _resn = _read_pdb_atoms(pdb_path)
                hits = np.where(resseq == number)[0]
                if len(hits):
                    chain = str(chains[hits[0]])

            options = bff.ProbeRotamerSiteOptions()
            options.potential = str(params.get("potential", "lj")).lower()
            options.temperature = float(params.get("temperature", 298.15))
            options.electrostatic = bool(params.get("electrostatic", False))
            options.sigma_scaling = float(params.get("sigma_scaling", 0.5))
            options.ignore_h = bool(params.get("ignore_h", True))

            pos_name = str(params.get("_position_name", f"{chain}{number}"))
            ens = bff.ProbeRotamerEnsemble.from_site(
                str(pdb_path), chain, number, library_spec, options, pos_name
            )
            step = _grid_step(params)
            av = AccessibleVolume(
                points=ens.points,
                grid_step=step,
                attachment_point=np.asarray(ens.attachment_point, dtype=float),
            )
            av.params = dict(params)
            av.params["simulation_type"] = "ROTAMER"
            av.params["rotamer_library"] = library_spec
            av.params["_rotamers_total"] = int(ens.n_rotamers)
            kept_count = (
                int(np.count_nonzero(ens.weights > 1e-6))
                if ens.partition > 0
                else ens.n_rotamers
            )
            av.params["_rotamers_kept"] = kept_count
            av.params["partition"] = float(ens.partition)
            av.params["effective_sample_size"] = float(ens.effective_sample_size)

            av.rotamers = ens
            av.conformer_coords = np.asarray(ens.atoms, dtype=float)
            av.conformer_atom_names = list(ens.atom_names)
            av.conformer_resnames = list(ens.resnames)
            av.orientations = (
                np.asarray(ens.orientations, dtype=float)
                if ens.has_orientations
                else None
            )
            av.energies = np.asarray(ens.energies, dtype=float)
            av.partition = float(ens.partition)
            return av
        except Exception as exc:
            logger.debug("IMP.bff rotamer ensemble computation bypassed or failed: %s", exc)
            if not Path(library_spec).is_file():
                raise

    # 2. Pure-Python fallback for multi-MODEL PDB libraries (or when IMP.bff is unavailable)
    library = load_rotamer_library(library_spec)
    anchors = params.get("anchor_atoms") or ("SG", "CB", "CA")
    if isinstance(anchors, str):
        anchors = tuple(a for a in anchors.replace(",", " ").split() if a)
    anchors = tuple(str(a).upper() for a in anchors)[:3]
    if len(anchors) != 3:
        raise ValueError("anchor_atoms needs three atom names, e.g. SG CB CA")
    xyz, names, chains, resseq, _resn = _read_pdb_atoms(pdb_path)
    chain = str(params.get("chain_identifier", "") or "")
    number = int(params.get("residue_seq_number", 0))
    mask = resseq == number
    if chain:
        mask &= chains == chain
    if not mask.any():
        raise ValueError(f"residue {chain}{number} is not in {Path(pdb_path).name}")
    # the attachment atom is the first anchor unless the position names one
    site = str(params.get("atom_name", "") or anchors[0]).upper()
    site_hits = np.where(mask & (np.char.strip(names) == site))[0]
    attachment = xyz[site_hits[0]] if len(site_hits) else xyz[np.where(mask)[0][0]]
    positions, weights, kept, placed_coords = rotamer_positions(
        xyz, names, mask, library, anchors,
        fluorophore_atom=str(params.get("fluorophore_atom", "") or ""),
        clash_distance=float(params.get("clash_distance", 3.0)),
        return_placed_coords=True,
    )
    points = np.column_stack([positions, weights]) if len(positions) else np.zeros((0, 4))
    step = _grid_step(params)
    av = AccessibleVolume(points=points, grid_step=step,
                          attachment_point=np.asarray(attachment, dtype=float))
    av.params = dict(params)
    av.params["simulation_type"] = "ROTAMER"
    av.params["rotamer_library"] = library_spec
    av.params["_rotamers_kept"] = int(len(kept))
    av.params["_rotamers_total"] = int(library.n_conformers)
    av.conformer_coords = placed_coords
    av.conformer_atom_names = list(library.atom_names)
    av.conformer_resnames = ["DYE"] * len(library.atom_names)
    return av


def _compute_av(pdb_path: str, params: dict):
    """AV1/AV3 through the labelling backends (IMP.bff / LabelLib)."""
    from .av import _compute_av_model  # noqa: PLC0415

    return _compute_av_model(pdb_path, params)


register_model(DyeModel("AV1", ("linker_length", "linker_width", "radius1"), _compute_av,
                        "one dye radius on a flexible linker (FPS AV1)"))
register_model(DyeModel("AV3", ("linker_length", "linker_width", "radius1", "radius2", "radius3"), _compute_av,
                        "three dye radii on a flexible linker (FPS AV3)"))
register_model(DyeModel("ROTAMER", ("rotamer_library", "clash_distance"), _compute_rotamer,
                        "explicit dye conformers from a library, superposed and clash-filtered"))
