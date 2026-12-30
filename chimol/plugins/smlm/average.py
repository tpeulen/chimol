"""File/display adapter for BFF's native SMLM particle-average pipeline.

All localization selection, particle alignment and density accumulation execute
in BFF. Arrays cross once on input and only maps/diagnostics cross on output.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def require_smlm_backend():
    try:
        from IMP import bff
    except ImportError as exc:
        raise RuntimeError("SMLM averaging requires IMP.bff; install/build imp-bff "
                           "with SMLM support to compute an average.") from exc

    required = ("SMLMIndex", "align_smlm_particles", "select_smlm_precision",
                "average_smlm_particles", "write_smlm_average_mrc")
    missing = [name for name in required if not hasattr(bff, name)]
    if missing:
        raise RuntimeError("This IMP.bff build lacks SMLM averaging; rebuild/update "
                           "imp-bff with SMLM support (missing " + ", ".join(missing) + ").")
    return bff


def compute_average(source, destination, *, particle_ids=(),
                    precision_limit_nm=(5.0, 5.0, 30.0),
                    min_localizations=80, robust_radius_nm=70.0,
                    grid_shape=(81, 81, 69), origin_nm=(-120.0, -120.0, -102.0),
                    voxel_nm=3.0, reference=None, angular_period_degrees=360.0,
                    intrinsic_sigma_nm=5.0):
    """Produce a measured 3D average, particle half maps and a provenance JSON.

    Input is a `.smlm.npz` with coordinates/sigmas in Angstrom, weights and
    particle_ids. It must explicitly identify 3D measurements in `__meta__`.
    Particle IDs are source IDs; empty selects all groups passing count gates.
    Precision gates are measured uncertainty limits, never a radius/shape mask.
    Without a reference, robust PCA frames preserve in-plane azimuth. A reference
    archive may provide expected emitter positions; native angular search and
    full 6D likelihood fitting then recover per-particle rotations. The positions
    are never replaced, scaled or duplicated by the reference.
    """
    source, destination = Path(source), Path(destination)
    with np.load(source, allow_pickle=False) as data:
        metadata = json.loads(str(data["__meta__"]))
        if metadata.get("dimensions") != 3 or metadata.get("units") != "angstrom":
            raise ValueError("3D averaging requires measured xyz and Angstrom units; "
                             "a 2D localization table cannot produce measured 3D density.")
        coordinates = np.ascontiguousarray(data["coords"], dtype=np.float64)
        sigmas = np.ascontiguousarray(data["sigmas"], dtype=np.float64)
        weights = np.ascontiguousarray(data["weights"], dtype=np.float64)
        groups = np.ascontiguousarray(data["particle_ids"], dtype=np.int32)
    bff = require_smlm_backend()
    raw = bff.SMLMIndex(coordinates.ravel(), sigmas.ravel(), weights, groups)
    index = bff.select_smlm_precision(raw, [float(v)*10.0 for v in precision_limit_nm])
    frames = bff.align_smlm_particles(index, list(particle_ids),
                                     robust_radius_nm*10.0, int(min_localizations))
    if len(frames.particle_ids) < 2:
        raise ValueError("A particle average with half maps needs at least two selected pores.")
    registration_report = {}
    ids, transforms = frames.particle_ids, frames.transforms
    if reference is not None:
        with np.load(reference, allow_pickle=False) as data:
            reference_meta = json.loads(str(data["__meta__"]))
            if reference_meta.get("units") != "angstrom":
                raise ValueError("Reference emitter positions must explicitly use Angstrom units")
            if "model_points" in data:
                expected = np.asarray(data["model_points"], dtype=np.float64)
                landmark_meta = reference_meta.get("expected_emitters", {"definition": "supplied emitter point model"})
            elif "nup96_terminal_proxy" in reference_meta:
                # The NPC snapshot also supplies labeled-terminal landmarks;
                # the general adapter otherwise accepts arbitrary emitters.
                landmark_meta = reference_meta["nup96_terminal_proxy"]
                expected = np.asarray(landmark_meta["coords_A"], dtype=np.float64)
            else:
                raise ValueError("Reference archive needs an explicit model_points array")
        model = bff.SMLMPointModel(expected.ravel())
        registration_options = bff.SMLMParticleRegistrationOptions()
        registration_options.angular_period = float(angular_period_degrees)*np.pi/180.0
        registration_options.angular_samples = 24
        registration_options.intrinsic_sigma = intrinsic_sigma_nm*10.0
        registration_options.roi_padding = 200.0
        registered = bff.register_smlm_particles(index, frames, model, registration_options)
        ids, transforms = registered.particle_ids, registered.transforms
        if len(ids) < 2:
            raise ValueError("Too few particles have supported reference-likelihood registration")
        registration_report = {
            "reference": reference_meta.get("source", Path(reference).name),
            "reference_species": reference_meta.get("species"),
            "expected_emitters": landmark_meta,
            "method": "coarse azimuth search followed by native full six-degree-of-freedom likelihood fit",
            "angular_samples": 24,
            "angular_period_degrees": float(angular_period_degrees),
            "intrinsic_sigma_nm": float(intrinsic_sigma_nm),
            "initial_mean_nll": np.asarray(registered.initial_nll).tolist(),
            "final_mean_nll": np.asarray(registered.final_nll).tolist(),
            "signal_fraction": np.asarray(registered.signal_fraction).tolist(),
            "iterations": [int(v) for v in registered.iterations],
            "converged": [bool(v) for v in registered.converged],
            "rejected_particle_ids": [int(v) for v in registered.rejected_ids],
            "limitations": "Fixed modeled terminal proxies omit SNAP/linker positions. "
                           "This is reference-assisted registration; angular model symmetry is prior information.",
        }
    options = bff.SMLMAverageOptions()
    options.min_localizations = int(min_localizations)
    result = bff.average_smlm_particles(
        index, ids, transforms, list(grid_shape),
        [float(v)*10.0 for v in origin_nm], [voxel_nm*10.0]*3, options)
    destination.parent.mkdir(parents=True, exist_ok=True)
    bff.write_smlm_average_mrc(result, str(destination))
    half_paths = [destination.with_name(destination.stem + suffix + ".mrc")
                  for suffix in ("_half1", "_half2")]
    for half, path in enumerate(half_paths, 1):
        bff.write_smlm_average_mrc(result, str(path), half)
    report = {
        "format": "chimol.smlm_average/1",
        "backend": "IMP.bff native SMLMIndex/align_smlm_particles/average_smlm_particles",
        "source": metadata,
        "source_file": source.name,
        "input_localizations": raw.get_number_of_localizations(),
        "precision_retained_localizations": index.get_number_of_localizations(),
        "selected_localizations": int(result.selected_localizations),
        "precision_limit_nm": list(precision_limit_nm),
        "min_localizations": int(min_localizations),
        "robust_radius_nm": float(robust_radius_nm),
        "selected_particle_ids": [int(v) for v in result.selected_ids],
        "localization_counts": [int(v) for v in result.localization_counts],
        "source_to_reference_transforms": np.asarray(result.transforms).reshape(-1, 3, 4).tolist(),
        "half1_particle_ids": [int(v) for v in result.half1_particle_ids],
        "half2_particle_ids": [int(v) for v in result.half2_particle_ids],
        "half_maps": [p.name for p in half_paths],
        "grid_shape_xyz": list(grid_shape),
        "origin_angstrom": [float(v)*10.0 for v in origin_nm],
        "voxel_angstrom": float(voxel_nm*10.0),
        "symmetry": "none",
        "registration": registration_report or "independent robust per-particle center and least-variance normal; in-plane azimuth retained",
        "normalization": "equal particle mass, normalized average and separately normalized particle half maps",
        "interpretation": "Measured Nup96 label density, not the density of all NPC proteins. "
                          "No reference positions are deposited in the density. "
                          "Half maps are disjoint particle averages conditional on the specified fixed reference.",
    }
    provenance = destination.with_suffix(".json")
    provenance.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    return destination, report
