"""IO/display boundary for native reference-only multicolor SMLM averaging.

Source channels must already share the authors' calibrated acquisition frame.
Only reference localizations choose particle poses; target measurements and
their own uncertainty are deposited unchanged through those rigid transforms.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import average
from .sources import digest


def compute_paired_average(source, destination, *, reference,
                           reference_layer, target_layer, component,
                           selection_column="layer",
                           target_source=None, target_selection_column=None,
                           source_metadata=None, min_reference_localizations=20,
                           min_target_localizations=1,
                           reference_precision_nm=(5, 5, 30),
                           target_precision_nm=(10, 10, 50),
                           grid_shape=(101, 101, 101), origin_nm=(-150, -150, -150),
                           voxel_nm=3, angular_period_degrees=360,
                           intrinsic_sigma_nm=5):
    """Register a reference channel, transfer its poses, and write target MRCs.

    ``layer`` is an export-specific selector, not a universal protein identifier.
    Its mapping must be checked against the acquisition's saved source settings.
    Particle IDs are paired only inside this acquisition. A separately extracted
    target table is allowed only when its source metadata confirms that same
    acquisition/frame/ROI namespace. Independent acquisitions must never be
    paired by their coincidentally equal numeric site IDs. CSV units are nm.
    """
    source, destination, reference = Path(source), Path(destination), Path(reference)
    target_source = Path(target_source) if target_source is not None else source
    target_selection_column = target_selection_column or selection_column
    if target_source == source and target_selection_column == selection_column and float(reference_layer) == float(target_layer):
        raise ValueError("Reference and target must select different verified source layers")
    bff = average.require_smlm_backend()
    required = ("read_smlm_csv", "SMLMCSVOptions", "transfer_smlm_registration")
    if any(not hasattr(bff, name) for name in required):
        raise RuntimeError("Rebuild IMP.bff with native CSV selection and paired registration")
    options = bff.SMLMCSVOptions()
    if not hasattr(options, "selection_column") or not hasattr(options, "selection_range"):
        raise RuntimeError("Rebuild IMP.bff: its native CSV channel-selection bindings are missing")

    def channel(path, column, layer, precision):
        options.selection_column = str(column)
        options.selection_range = [float(layer), float(layer)]
        raw = bff.read_smlm_csv(str(path), 10, [], options)
        selected = bff.select_smlm_precision(raw, [float(v)*10 for v in precision])
        return selected, raw.get_number_of_localizations()

    reference_data, raw_reference_count = channel(source, selection_column, reference_layer, reference_precision_nm)
    target_data, raw_target_count = channel(target_source, target_selection_column, target_layer, target_precision_nm)
    frames = bff.align_smlm_particles(reference_data, [], 700, int(min_reference_localizations))
    if len(frames.particle_ids) < 2:
        raise ValueError("Too few source reference particles pass precision/count gates")
    with np.load(reference, allow_pickle=False) as archive:
        metadata = json.loads(str(archive["__meta__"]))
        if metadata.get("units") != "angstrom":
            raise ValueError("Expected emitter coordinates must use explicit Angstrom units")
        if "model_points" in archive:
            expected = np.asarray(archive["model_points"], dtype=np.float64)
            emitter_definition = metadata.get("expected_emitters", "supplied emitter model")
        else:
            proxy = metadata.get("nup96_terminal_proxy")
            if proxy is None:
                raise ValueError("Reference must declare explicit expected emitter positions")
            expected = np.asarray(proxy["coords_A"], dtype=np.float64)
            emitter_definition = proxy["definition"]
    policy = bff.SMLMParticleRegistrationOptions()
    policy.angular_samples = 24
    policy.angular_period = float(angular_period_degrees)*np.pi/180
    policy.intrinsic_sigma = float(intrinsic_sigma_nm)*10
    policy.roi_padding = 200
    fitted = bff.register_smlm_particles(reference_data, frames,
                                        bff.SMLMPointModel(expected.ravel()), policy)
    paired = bff.transfer_smlm_registration(fitted, target_data, int(min_target_localizations))
    if len(paired.particle_ids) < 2:
        raise ValueError("Too few targets have matching accepted reference-site poses")
    averaging = bff.SMLMAverageOptions()
    averaging.min_localizations = int(min_target_localizations)
    result = bff.average_smlm_particles(
        target_data, paired.particle_ids, paired.transforms, list(grid_shape),
        [float(v)*10 for v in origin_nm], [float(voxel_nm)*10]*3, averaging)
    destination.parent.mkdir(parents=True, exist_ok=True)
    bff.write_smlm_average_mrc(result, str(destination))
    half_paths = [destination.with_name(destination.stem+suffix+".mrc")
                  for suffix in ("_half1", "_half2")]
    for half, path in enumerate(half_paths, 1):
        bff.write_smlm_average_mrc(result, str(path), half)
    report = {
        "format": "chimol.smlm_paired_average/1", "component": str(component),
        "source_file": source.name, "source_sha256": digest(source),
        "source": source_metadata or {}, "source_unit": "nm", "output_unit": "angstrom",
        "reference_layer": float(reference_layer), "target_layer": float(target_layer),
        "selection_column": str(selection_column),
        "target_source_file": target_source.name, "target_source_sha256": digest(target_source),
        "target_selection_column": str(target_selection_column),
        "raw_reference_localizations": int(raw_reference_count),
        "raw_target_localizations": int(raw_target_count),
        "precision_reference_localizations": reference_data.get_number_of_localizations(),
        "precision_target_localizations": target_data.get_number_of_localizations(),
        "selected_target_localizations": int(result.selected_localizations),
        "reference_precision_nm": list(reference_precision_nm),
        "target_precision_nm": list(target_precision_nm),
        "min_reference_localizations": int(min_reference_localizations),
        "min_target_localizations": int(min_target_localizations),
        "expected_emitters": emitter_definition,
        "angular_period_degrees": float(angular_period_degrees),
        "intrinsic_reference_sigma_nm": float(intrinsic_sigma_nm),
        "accepted_reference_particle_ids": [int(v) for v in fitted.particle_ids],
        "selected_particle_ids": [int(v) for v in paired.particle_ids],
        "target_localization_counts": [int(v) for v in result.localization_counts],
        "rejected_particle_ids": [int(v) for v in paired.rejected_ids],
        "reference_initial_mean_nll": np.asarray(paired.initial_nll).tolist(),
        "reference_final_mean_nll": np.asarray(paired.final_nll).tolist(),
        "reference_converged": [bool(v) for v in paired.converged],
        "source_to_reference_transforms": np.asarray(paired.transforms).reshape(-1, 3, 4).tolist(),
        "half1_particle_ids": [int(v) for v in result.half1_particle_ids],
        "half2_particle_ids": [int(v) for v in result.half2_particle_ids],
        "half_maps": [p.name for p in half_paths],
        "grid_shape_xyz": list(grid_shape), "origin_angstrom": [float(v)*10 for v in origin_nm],
        "voxel_angstrom": float(voxel_nm)*10,
        "method": "Native reference-only six-degree-of-freedom registration; paired target covariance deposition",
        "limitations": "Target geometry never chooses poses. Fixed-reference symmetry ambiguity is inherited. "
                       "Independent partner acquisitions, not simultaneous six-color measurement. "
                       "No additional chromatic calibration is estimated; SNAP/antibody/linker offsets remain.",
    }
    destination.with_suffix(".json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    return destination, report
