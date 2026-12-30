"""Writing a chosen rotamer into the structure -- the one place it happens.

The wizard's *Apply* and the ``mutate`` command do the same thing here, through
the same function, and they used to do it through the same **method**: the
wizard reached into the command object for ``cmd._apply_mutation``. That worked
only while both halves lived in one mixin, and stopped silently the moment the
command became a plugin's -- the wizard's Apply left the residue exactly as it
was, reported nothing, and the test that caught it was checking the residue
name rather than the message.

A function, in the feature's own package, is what neither half has to reach
across a layer for.
"""

from __future__ import annotations

import numpy as np

from chimol.i18n import tr


def apply_mutation(cmd, viewer, obj_id, obj_name, atoms, result) -> None:
    """Replace the residue's rows with the built ones, in place.

    In place, not appended: the atom table is in file order and a residue
    that jumps to the end of it breaks every reader of that order -- the
    sequence strip, the backbone trace, the bond inference that walks
    neighbouring residues.
    """
    site = result.site
    rotamer = result.rotamer
    indices = sorted(site.indices)
    first = indices[0]
    template = atoms[first]
    names = atoms.dtype.names or ()

    rows = []
    for position, (atom_name, element) in enumerate(zip(site.names, site.elements)):
        row = np.array(template, dtype=atoms.dtype).copy()
        if "atom_name" in names:
            row["atom_name"] = atom_name
        if "element" in names:
            row["element"] = element
        if "res_name" in names:
            row["res_name"] = result.residue_name
        if "radius" in names:
            from ...analysis.clashes import DEFAULT_VDW, VDW_RADII

            row["radius"] = VDW_RADII.get(str(element).upper(), DEFAULT_VDW)
        row["xyz"] = rotamer.coords[position]
        rows.append(row)

    keep = np.ones(len(atoms), dtype=bool)
    keep[indices] = False
    rebuilt = np.concatenate([
        atoms[keep][:first],
        np.array(rows, dtype=atoms.dtype),
        atoms[keep][first:],
    ])

    entry = viewer.objects.get(obj_id)
    entry.state.atoms = rebuilt
    entry.state.all_atom_coords = None
    entry.state.coords = None
    # Everything else indexed by atom -- colours, masks, per-atom overrides
    # -- is now the wrong length, and the load path re-derives all of it.
    for field_name in (
        "colors_per_atom_override", "protected_mask", "masked_mask",
        "all_atom_res_ids", "all_atom_radii",
    ):
        if hasattr(entry.state, field_name):
            setattr(entry.state, field_name, None)
    cmd._rebuild_after_coordinate_change(viewer, obj_id)
    # The residue is a different residue now, so every view of the sequence
    # is stale -- the strip, the docked list and the object row. The viewer
    # re-derives its own arrays through `set_structure`; the window has to
    # be told, or the strip goes on showing the letter of the residue that
    # is no longer there.
    window = cmd._require_window_and_viewer()[0]
    for refresh in ("refresh_objects", "update_sequence_view",
                    "sync_internal_gui"):
        method = getattr(window, refresh, None)
        if callable(method):
            try:
                method()
            except Exception:
                pass
    cmd._emit_message(
        tr("mutate: {obj_name} residue is now {residue_name} (strain {strain:.2f})").format(obj_name=obj_name, residue_name=result.residue_name, strain=rotamer.strain)
    )