from __future__ import annotations

import logging
import hashlib
import time
from collections.abc import Sequence
from contextlib import contextmanager
from importlib import import_module
from typing import Any

import numpy as np
# No GUI toolkit here: ``Viewer`` is the object store, the scene builder and
# everything ``commands/`` drives, and every host hands it a renderer. Its
# widget base, signals and timer are `chimol.core.toolkit`'s stand-ins.
from emtk.events import CONTROL_MODIFIER
from ..toolkit import Signal, Timer, WidgetBase

from ...analysis.atom_classes import classify_atoms
from ...analysis.side_chain_helper import hidden_backbone_bonds
from ...analysis.ss import assign_ss_c3_from_atoms
from ..colors import (
    as_rgba,
    _build_chain_color_array,
    _build_element_color_array,
    _build_residue_color_array,
    _build_sequence_gradient_colors,
    _build_ss_color_array,
    _three_to_one_array,
)
from ..settings.config import (
    _DISPLAY_CONFIG,
    register_update_listener,
    unregister_update_listener,
)
from ...io.atoms import bead_mask
from ..model.objects import ObjectRegistry
from ...io.structure import parse_pdb_secondary_structure
from ...io.mmcif_ss import MMCIF_SUFFIXES, parse_mmcif_secondary_structure

#: Files whose own secondary-structure records are read at load (PDB HELIX/SHEET,
#: mmCIF _struct_conf/_struct_sheet_range).
DEPOSITED_SS_SUFFIXES = (".pdb", ".ent", ".pqr", ".brk") + MMCIF_SUFFIXES
from ...geometry import (
    bond_line_segments,
    _build_bond_pairs,
    build_bond_pairs_by_element,
    _build_sphere_mesh,
    _build_stick_mesh,
    _build_trace_ups,
    backbone_index_map,
    _compute_center_radius,
    directional_occlusion,
    occlusion_from_spheres,
    _extract_ca_trace,
    _generate_cartoon_tube_arrays,
    _generate_cartoon_tube_arrays_many,
    _generate_nucleic_cartoon_arrays,
    _generate_surface_mesh_from_density,
    _generate_surface_mesh_edt,
    _generate_surface_mesh_from_gaussians,
    _generate_surface_mesh_from_points,
    _generate_trace_arrays,
    _get_surface_atom_mask,
    nonbonded_crosses,
    shade_from_atoms,
    unbonded_mask,
)
from ...geometry import dust as geometry_dust
from ...geometry import refine as geometry_refine
from ...render.backend import Renderer
from ...render.surface_quality import (
    SURFACE_QUALITY,
    apply_surface_quality,
    is_splat_quality,
)
from ..model.object_state import (
    _MolViewObjectEntry,
    _MolViewObjectState,
    _StateField,
    copy_state,
)
from ...render.scene import Geometry, Material, Scene, SceneObject
from ..services.undo import UndoRing
from ..services.playback import Playback
from ..services.events import EventBus
from ..services.representations import REPRESENTATIONS, BuildContext, RepState, rep_view
from ..model.atoms_util import _bead_mask, _ca_indices_for, _is_bead_model
from ..services.occlusion import (
    _DEFAULT_ATOM_RADIUS_A,
    _estimate_ambient_occlusion,
    _expand_occlusion,
    _occlusion_enabled,
    occlusion_wanted,
)
from ..services.trajectory import (
    _align_ups_to_previous,
    _apply_frame_appearance,
    _apply_rigid_transform,
    _coerce_covariance_array,
    _coerce_rotation_translation,
    _copy_array,
    _frame_blend,
    _publish_frame_cell,
    _rgba,
    _smooth_frame,
)
from ..model.volume import (
    _DEFAULT_MAP_COLOR,
    _SOLID_TRANSPARENCY_DEPTH,
    _SOLID_VOXEL_LIMIT_M,
    _VOLUME_PREVIEW_LIMIT_M,
    _VOLUME_QUALITY_PRESETS,
    _default_volume_levels,
    _solid_transfer_points,
)
from ...geometry.edges import _dash_segments, _square_mesh_edges, _triangle_edges
from ...render.surface_quality import _surface_grid_cap
from ..camera.view_state import framing_centre, framing_radius, instanced_framing_points

logger = logging.getLogger(__name__)











def _get_picking_module():
    try:
        return import_module("chimol.render.picking")
    except Exception:
        return None

































































