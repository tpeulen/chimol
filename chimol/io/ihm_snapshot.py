"""Compact, browser-ready snapshots of bead-only PDB-IHM structures.

The live PDB-IHM reader remains the authority.  A snapshot is its parsed
result in five compressed arrays: bead coordinates/radii, chain and residue
identity, and the molecule label used by the hierarchy.  It avoids both a
multi-megabyte network request and main-thread CIF tokenization in Pyodide.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .atoms import BEAD_RES_NAME, make_bead_rows

SNAPSHOT_SUFFIX = ".ihm.npz"
_FORMAT = "chimol.ihm_snapshot/1"


def is_snapshot(path) -> bool:
    return str(path).lower().endswith(SNAPSHOT_SUFFIX)


def write_ihm_snapshot(payload, path, *, accession: str = "", source: str = "") -> Path:
    """Write a bead-only :class:`StructurePayload` as a compressed snapshot."""
    destination = Path(path)
    if not is_snapshot(destination):
        destination = destination.with_name(destination.name + SNAPSHOT_SUFFIX)

    coords = np.asarray(payload.coords, dtype=np.float32)
    radii = np.asarray(payload.atom_radii, dtype=np.float32).reshape(-1)
    atoms = np.asarray(payload.atoms)
    if coords.ndim != 2 or coords.shape[1] != 3 or len(radii) != len(coords):
        raise ValueError("IHM snapshot needs matching (N,3) coordinates and radii")
    if atoms.dtype.names is None or not {"chain", "res_id"}.issubset(atoms.dtype.names):
        raise ValueError("IHM snapshot needs chain and residue identity")

    molecule_by_chain: dict[str, str] = {}
    hierarchy = getattr(payload, "hierarchy", None)
    for molecule in getattr(hierarchy, "children", ()) or ():
        for chain in getattr(molecule, "children", ()) or ():
            molecule_by_chain[str(getattr(chain, "chain_id", "") or "")] = str(
                getattr(molecule, "name", "") or "unnamed"
            )
    chains = np.asarray(atoms["chain"], dtype="U4")
    molecules = np.asarray(
        [molecule_by_chain.get(str(chain), str(chain) or "unnamed") for chain in chains],
        dtype="U32",
    )
    # Crowd shading is a geometry-only quantity and is especially expensive
    # in Pyodide's scalar cell-list walk. Compute it once in raw coordinates;
    # uniform centring/scaling does not change the neighbour relation.
    from ..geometry import _estimate_ambient_occlusion

    spread = float(np.percentile(
        np.linalg.norm(coords - coords.mean(axis=0), axis=1), 95
    ))
    ao_radius_fraction = 0.02
    ao_max_neighbors = 24
    ao_radius = max(0.4, spread * ao_radius_fraction)
    occlusion = _estimate_ambient_occlusion(
        coords, radius=ao_radius,
        max_neighbors=ao_max_neighbors,
    )
    meta = {
        "format": _FORMAT,
        "accession": str(accession),
        "source": str(source),
        "ao_radius_fraction": ao_radius_fraction,
        "ao_radius": ao_radius,
        "ao_max_neighbors": ao_max_neighbors,
    }
    np.savez_compressed(
        destination,
        coords=coords,
        radii=radii,
        chains=chains,
        res_ids=np.asarray(atoms["res_id"], dtype=np.int32),
        molecules=molecules,
        occlusion=np.asarray(occlusion, dtype=np.float32),
        __meta__=np.asarray(json.dumps(meta)),
    )
    return destination


def read_ihm_snapshot(path):
    """Read a snapshot into the common structure payload used by every host."""
    from ..core.model.hierarchy import HierarchyNode
    from .structure import StructurePayload

    with np.load(Path(path), allow_pickle=False) as archive:
        meta = json.loads(str(archive["__meta__"]))
        if meta.get("format") != _FORMAT:
            raise ValueError(f"{path}: unknown IHM snapshot format")
        coords = np.asarray(archive["coords"], dtype=float)
        radii = np.asarray(archive["radii"], dtype=float)
        chains = np.asarray(archive["chains"], dtype=str)
        res_ids = np.asarray(archive["res_ids"], dtype=int)
        molecules = np.asarray(archive["molecules"], dtype=str)
        occlusion = np.asarray(archive["occlusion"], dtype=float)

    n = len(coords)
    if any(len(values) != n for values in (
        radii, chains, res_ids, molecules, occlusion
    )):
        raise ValueError(f"{path}: IHM snapshot arrays have different lengths")
    atoms = make_bead_rows(coords, chain_ids=chains, res_ids=res_ids)
    atoms["i"] = np.arange(n, dtype=np.int32)
    atoms["atom_id"] = np.arange(1, n + 1, dtype=np.int32)
    atoms["radius"] = radii
    atoms["mass"] = 12.0

    root = HierarchyNode(
        name=str(meta.get("accession") or Path(path).stem), node_type="ROOT",
        atom_indices=list(range(n)),
    )
    molecule_nodes: dict[str, HierarchyNode] = {}
    rows_by_chain: dict[str, list[int]] = {}
    molecule_by_chain: dict[str, str] = {}
    for index, (chain, molecule) in enumerate(zip(chains, molecules)):
        rows_by_chain.setdefault(str(chain), []).append(index)
        molecule_by_chain.setdefault(str(chain), str(molecule))
    for chain, rows in rows_by_chain.items():
        label = molecule_by_chain[chain]
        molecule = molecule_nodes.get(label)
        if molecule is None:
            molecule = root.add_child(HierarchyNode(name=label, node_type="MOLECULE"))
            molecule_nodes[label] = molecule
        molecule.add_child(
            HierarchyNode(
                name=chain, node_type="CHAIN", chain_id=chain,
                copy_index=len(molecule.children), atom_indices=rows,
            )
        )
        molecule.atom_indices.extend(rows)

    seen: set[tuple[str, int]] = set()
    trace_indices: list[int] = []
    for index, key in enumerate(zip(chains.tolist(), res_ids.tolist())):
        if key not in seen:
            seen.add(key)
            trace_indices.append(index)
    trace = np.asarray(trace_indices, dtype=np.intp)
    return StructurePayload(
        coords=coords,
        trace_coords=coords[trace] if len(trace) >= 2 else None,
        res_ids=res_ids[trace],
        res_names=np.full(len(trace), BEAD_RES_NAME, dtype=object),
        chain_ids=chains[trace],
        atoms=atoms,
        atom_radii=radii,
        reader="ihm_snapshot",
        hierarchy=root,
        extras={
            "ihm_accession": meta.get("accession"),
            "ihm_source": meta.get("source"),
            "bead_occlusion": {
                "values": occlusion,
                "radius_fraction": float(meta.get("ao_radius_fraction", 0.02)),
                "radius": float(meta.get("ao_radius", 0.0)),
                "max_neighbors": int(meta.get("ao_max_neighbors", 24)),
            },
        },
    )


__all__ = [
    "SNAPSHOT_SUFFIX", "is_snapshot", "read_ihm_snapshot", "write_ihm_snapshot",
]
