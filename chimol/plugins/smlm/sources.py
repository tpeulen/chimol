"""Prepare measured NPC localizations and a human scaffold for native averaging.

This IO adapter performs no particle selection, averaging, registration,
or model fitting. Run from any directory with an existing NumPy installation::

    python tools/build_npc_average_inputs.py

Downloads and the extracted source MAT stay under .omx/artifacts/npc_sources.
The two NPZ outputs use Angstrom coordinates. The model is a C-alpha display
snapshot of 7R5J assembly 1, not a PDB-IHM deposition or a fluorescence fit.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]

TUTORIAL_URL = "https://www.embl.de/download/ries/LocMoFit/tutorials_data.zip"
TUTORIAL_MEMBER = "U2OS_Nup96_BG-AF647_demo_sml.mat"
MODEL_URL = "https://files.rcsb.org/download/7R5J.cif.gz"
DEFAULT_CACHE = ROOT / ".omx/artifacts/npc_sources"
DEFAULT_OUTPUT = ROOT / "chimol/data/demos"


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            result.update(chunk)
    return result.hexdigest()


def cache_source(path: Path, url: str, local: Path | None = None) -> Path:
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        if local is not None and local.is_file():
            shutil.copyfile(local, path)
        else:
            print(f"Downloading {url}", flush=True)
            from ...io.net import download

            partial = path.with_name(path.name + ".part")
            partial.write_bytes(download(url, timeout=60))
            partial.replace(path)
    return path


def write_localizations(bundle: Path, cache: Path, output: Path) -> dict:
    from chimol.io.mat5 import read_mat5

    with zipfile.ZipFile(bundle) as archive:
        raw = archive.read(TUTORIAL_MEMBER)
    mat = cache / TUTORIAL_MEMBER
    if not mat.is_file() or hashlib.sha256(mat.read_bytes()).digest() != hashlib.sha256(raw).digest():
        mat.write_bytes(raw)
    source = read_mat5(mat)["saveloc"]
    loc = {name: np.asarray(values).reshape(-1)
           for name, values in source["loc"].items()}
    coords_nm = np.column_stack([loc[name] for name in ("xnm", "ynm", "znm")])
    sigma_nm = np.column_stack([loc[name] for name in ("xnmerr", "ynmerr", "locprecznm")])
    n = len(coords_nm)
    if any(len(values) != n for values in loc.values()):
        raise ValueError("Source localization columns have different lengths")
    groups = loc["sitenumbers"]
    if not np.all(np.isfinite(groups) & (groups >= 0) & (groups == np.floor(groups))):
        raise ValueError("Source site IDs must be finite, nonnegative integers")
    invalid_coords = ~np.isfinite(coords_nm).all(axis=1)
    invalid_sigma = ~np.isfinite(sigma_nm).all(axis=1)
    nonpositive_sigma = (sigma_nm <= 0).any(axis=1)
    keep = ~(invalid_coords | invalid_sigma | nonpositive_sigma)
    particle_ids = np.where(groups > 0, groups, -1).astype(np.int32)
    ids, counts = np.unique(particle_ids[keep], return_counts=True)
    meta = {
        "format": "chimol.smlm_particles/1", "units": "angstrom", "dimensions": 3,
        "source": TUTORIAL_URL, "source_member": TUTORIAL_MEMBER,
        "source_zip_sha256": digest(bundle),
        "source_member_sha256": hashlib.sha256(raw).hexdigest(),
        "species": "Homo sapiens", "cell_line": "U2OS",
        "label": "Nup96-SNAP, BG-Alexa Fluor 647",
        "source_units": "nm", "coordinate_multiplier": 10.0,
        "coordinate_fields": ["xnm", "ynm", "znm"],
        "sigma_fields": ["xnmerr", "ynmerr", "locprecznm"],
        "sigma_convention": "source per-axis standard deviations, no clipping",
        "weights": "one per measured localization; photons retained separately",
        "source_rows": "zero-based index in saveloc.loc before validity rejection",
        "group_provenance": "saveloc.loc.sitenumbers; positive IDs retained; 0 -> -1",
        "pipeline": ["source SMAP localization/segmentation/cleanup",
                     "source depth-dependent correction (znm_original preserved)",
                     "reject nonfinite coordinates or nonfinite/nonpositive sigmas",
                     "convert coordinates and sigmas from nm to angstrom"],
        "selection": "all valid source rows, including unassigned rows",
        "fits": "none; tutorial settings are starting parameters, not saved fitted poses",
        "input_rows": n, "output_rows": int(keep.sum()),
        "rejected_rows": int((~keep).sum()),
        "invalid_coordinate_rows": int(invalid_coords.sum()),
        "nonfinite_sigma_rows": int(invalid_sigma.sum()),
        "nonpositive_sigma_rows": int(nonpositive_sigma.sum()),
        "group_counts": {str(int(i)): int(c) for i, c in zip(ids, counts)},
        "roi_manager_site_count": int(np.asarray(source["siteexplorer"]["numberOfSites"]).item()),
        "known_empty_roi_id": 664,
        "source_column_units": {
            name: "nm" if name.endswith(("nm", "nmerr")) or name == "znm_original"
            else "source units" for name in loc if name not in ("xnm", "ynm", "znm")
        },
    }
    arrays = {
        "coords": (coords_nm[keep].astype(np.float64) * 10).astype(np.float32),
        "sigmas": (sigma_nm[keep].astype(np.float64) * 10).astype(np.float32),
        "weights": np.ones(int(keep.sum()), dtype=np.float32),
        "particle_ids": particle_ids[keep],
        "source_rows": np.flatnonzero(keep).astype(np.int32),
        "__meta__": np.asarray(json.dumps(meta, ensure_ascii=False, sort_keys=True)),
    }
    arrays.update({name: values[keep] for name, values in loc.items()
                   if name not in ("xnm", "ynm", "znm")})
    np.savez_compressed(output, **arrays)
    return meta


def read_model(path: Path) -> tuple[dict, list[dict]]:
    """Reuse the CIF metadata reader without materializing its atom table."""
    from chimol.io.cif_tables import read_cif_tables

    metadata: list[str] = []
    columns: list[str] = []
    ca: list[dict] = []
    in_atoms = False
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("_atom_site."):
                if not in_atoms:
                    # Drop the loop marker: its columns/rows are handled below.
                    if metadata[-1].strip() != "loop_":
                        raise ValueError("Expected an atom_site loop")
                    metadata.pop()
                in_atoms = True
                columns.append(line.strip().split(".", 1)[1])
            elif in_atoms:
                if line.strip() == "#":
                    in_atoms = False
                    metadata.append(line)
                else:
                    fields = line.split()
                    if len(fields) != len(columns):
                        raise ValueError("Unsupported multiline atom_site row")
                    if fields[columns.index("label_atom_id")] == "CA":
                        row = dict(zip(columns, fields))
                        if row["pdbx_PDB_model_num"] != "1" or row["label_alt_id"] not in (".", "A"):
                            raise ValueError("Unexpected alternate CA or multiple structural models")
                        ca.append(row)
            else:
                metadata.append(line)
    if not ca:
        raise ValueError("7R5J source has no C-alpha coordinates")
    return read_cif_tables("".join(metadata)), ca


def write_model(path: Path, output: Path) -> dict:
    from IMP import bff

    tables, ca = read_model(path)
    entities = {row["id"]: row["pdbx_description"] for row in tables["_entity"]}
    asym_entities = {row["id"]: row["entity_id"] for row in tables["_struct_asym"]}
    species = {row["pdbx_organism_scientific"] for row in tables["_entity_src_nat"]}
    if species != {"Homo sapiens"}:
        raise ValueError(f"Unexpected structural model species: {species}")
    prototype = np.asarray([[float(row[f"Cartn_{axis}"]) for axis in "xyz"] for row in ca])
    source_chains = np.asarray([row["label_asym_id"] for row in ca])
    res_ids = np.asarray([int(row["label_seq_id"]) for row in ca], dtype=np.int32)
    if not np.isfinite(prototype).all():
        raise ValueError("Nonfinite scaffold coordinates")
    if len(set(zip(source_chains.tolist(), res_ids.tolist()))) != len(ca):
        raise ValueError("Duplicate source chain/residue C-alpha identity")
    operators = {}
    for row in tables["_pdbx_struct_oper_list"]:
        matrix = np.eye(4)
        for i in range(3):
            matrix[i, 3] = float(row[f"vector[{i+1}]"])
            for j in range(3):
                matrix[i, j] = float(row[f"matrix[{i+1}][{j+1}]"])
        if not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-7):
            raise ValueError("Assembly operator is not rigid")
        operators[row["id"]] = matrix
    generators = [row for row in tables["_pdbx_struct_assembly_gen"] if row["assembly_id"] == "1"]
    operator_ids = [row["oper_expression"] for row in generators]
    if len(generators) != 8 or set(operator_ids) != set("12345678"):
        raise ValueError("Expected the eight deposited 7R5J assembly-1 operators")
    matrices = np.asarray([operators[i] for i in operator_ids])
    nup96_entity = next(k for k, name in entities.items() if name == "Nuclear pore complex protein Nup96")
    terminal_rows = []
    for chain in sorted(set(source_chains)):
        if asym_entities[chain] == nup96_entity:
            indices = np.flatnonzero(source_chains == chain)
            terminal_rows.append(indices[np.argmax(res_ids[indices])])
    if len(terminal_rows) != 4:
        raise ValueError("Expected four Nup96 chains in the asymmetric unit")
    terminals = np.concatenate([
        np.asarray(bff.transform_smlm_points(prototype[terminal_rows].ravel(), m[:3].ravel())).reshape(-1, 3)
        for m in matrices])
    frame = np.asarray(bff.get_smlm_assembly_frame(matrices[:, :3, :].ravel(), terminals.ravel()))
    center = frame[:3]
    axis_point = center.copy()
    axis_residual = float(frame[6])
    if axis_residual > 1e-4:
        raise ValueError("Operators do not share the expected fixed pore axis")
    coords, chains, molecules, residues = [], [], [], []
    prototype_rows: list[np.ndarray] = []
    op_rows: list[np.ndarray] = []
    chain_labels = {}
    for generator in generators:
        op_id = generator["oper_expression"]
        selected = np.flatnonzero(np.isin(source_chains, generator["asym_id_list"].split(",")))
        m = operators[op_id]
        placement = m[:3].copy()
        placement[:, 3] -= center
        coords.append(np.asarray(bff.transform_smlm_points(
            prototype[selected].ravel(), placement.ravel())).reshape(-1, 3))
        ids = [f"{chain}{op_id}" for chain in source_chains[selected]]
        chains.extend(ids)
        for index, chain_id in zip(selected, ids):
            row = ca[index]
            entity_id = row["label_entity_id"]
            if entity_id != asym_entities[row["label_asym_id"]]:
                raise ValueError("Atom and structural chain entity IDs disagree")
            molecules.append(entities[entity_id])
            chain_labels[chain_id] = {"label_asym_id": row["label_asym_id"],
                                      "auth_asym_id": row["auth_asym_id"],
                                      "entity_id": entity_id, "operator_id": op_id}
        residues.append(res_ids[selected])
        prototype_rows.append(selected.astype(np.int32))
        op_rows.append(np.full(len(selected), int(op_id), dtype=np.uint8))
    coords = np.concatenate(coords).astype(np.float32)
    if len(coords) != 8 * len(prototype) or len(chain_labels) != 808:
        raise ValueError("Incomplete biological assembly")
    transformed_terminals = terminals - center
    spread = float(np.percentile(np.linalg.norm(coords - coords.mean(axis=0), axis=1), 95))
    meta = {
        "format": "chimol.ihm_snapshot/1", "accession": "7R5J assembly 1",
        "source": MODEL_URL, "source_sha256": digest(path), "species": "Homo sapiens",
        "label": "coarse Cα scaffold, human 7R5J, rigid frame only",
        "units": "angstrom", "dimensions": 3,
        "representation": "one display bead per deposited C-alpha",
        "geometry": "full biological assembly 1, eight exact deposited operators",
        "prototype_ca_count": len(prototype), "assembled_ca_count": len(coords),
        "prototype_chain_count": len(set(source_chains)), "assembled_chain_count": len(chain_labels),
        "assembly_operators": {k: v.tolist() for k, v in operators.items()},
        "assembly_generators": generators, "chain_labels": chain_labels, "entities": entities,
        "deposited_pore_axis_point_A": axis_point.tolist(),
        "deposited_pore_axis_direction": [0.0, 0.0, 1.0],
        "axis_operator_residual_A": float(axis_residual),
        "deposited_frame_center_A": center.tolist(),
        "frame_operation": "assembled coordinate minus deposited_frame_center_A; no rotation or scaling",
        "frame_translation_A": (-center).tolist(),
        "nup96_terminal_proxy": {
            "definition": "last modeled C-alpha per Nup96 chain; not a fluorophore coordinate",
            "source_chains": source_chains[terminal_rows].tolist(),
            "label_seq_ids": res_ids[terminal_rows].tolist(),
            "auth_seq_ids": [int(ca[i]["auth_seq_id"]) for i in terminal_rows],
            "assembled_count": len(terminals),
            "coords_A": transformed_terminals.tolist(),
            "mean_z_A": float(transformed_terminals[:, 2].mean()),
            "z_range_A": [float(transformed_terminals[:, 2].min()), float(transformed_terminals[:, 2].max())],
            "radial_range_A": [float(np.linalg.norm(transformed_terminals[:, :2], axis=1).min()),
                               float(np.linalg.norm(transformed_terminals[:, :2], axis=1).max())],
        },
        "model_fit": "none; independently deposited structural reference, no density-based fit",
        "radius_A": 1.7, "radius_semantics": "C-alpha display sphere radius, not uncertainty",
        "occlusion": "neutral zero (fully exposed); not computed from geometry",
        "ao_radius_fraction": 0.02, "ao_radius": max(4.0, spread * 0.02),
        "ao_max_neighbors": 24,
    }
    np.savez_compressed(
        output, coords=coords, radii=np.full(len(coords), 1.7, dtype=np.float32),
        chains=np.asarray(chains), molecules=np.asarray(molecules),
        res_ids=np.concatenate(residues), occlusion=np.zeros(len(coords), dtype=np.float32),
        prototype_rows=np.concatenate(prototype_rows), operator_ids=np.concatenate(op_rows),
        __meta__=np.asarray(json.dumps(meta, ensure_ascii=False, sort_keys=True)),
    )
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tutorial", type=Path, default=Path("tutorials_data.zip"))
    parser.add_argument("--model", type=Path, default=Path("chimol-human-npc-7r5j.cif.gz"))
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tutorial = cache_source(args.cache_dir / "tutorials_data.zip", TUTORIAL_URL, args.tutorial)
    model = cache_source(args.cache_dir / "7R5J.cif.gz", MODEL_URL, args.model)
    localizations = args.output_dir / "npc_localizations.smlm.npz"
    scaffold = args.output_dir / "npc_human_scaffold.ihm.npz"
    loc_meta = write_localizations(tutorial, args.cache_dir, localizations)
    model_meta = write_model(model, scaffold)
    landmark_summary = {k: v for k, v in model_meta["nup96_terminal_proxy"].items()
                        if k != "coords_A"}
    print(json.dumps({
        "localizations": {"path": str(localizations), "bytes": localizations.stat().st_size,
                          "rows": loc_meta["output_rows"], "rejected": loc_meta["rejected_rows"]},
        "scaffold": {"path": str(scaffold), "bytes": scaffold.stat().st_size,
                     "prototype_ca": model_meta["prototype_ca_count"],
                     "assembled_ca": model_meta["assembled_ca_count"],
                     "deposited_frame_center_A": model_meta["deposited_frame_center_A"],
                     "nup96_terminal_proxy": landmark_summary},
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
