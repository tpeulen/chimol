"""Sticks: bonds as analytic cylinders, to ChimeraX's stick model.

What "parity" means here, concretely
------------------------------------

ChimeraX renders a bond as two **half** cylinders joined at the midpoint,
each carrying its own atom's colour, each an exact circle in silhouette and
shaded like a rod. Measured on the 1.11 app bundle (this machine):

* ``style stick`` puts ``display_radius`` **0.2 A** on every atom -- the
  ``sticks.radius`` default now, where 0.15 left every bond thinner than the
  shading it was supposed to carry;
* the colour split sits at the midpoint, hard, not a gradient along the tube;
* the atom is a sphere of the bond's radius, so every joint and every free end
  is round;
* a bond whose data carries an order (``add_bond i, j, order=2``) draws its
  extra cylinders **beside** the first, symmetric about the bond axis and at
  a reduced radius, the way ChimeraX lays a double bond out. PDB carries no
  orders, so an ordinary protein is drawn single-bonded, exactly as
  ChimeraX draws it.

How a half ends
------------------------------

Each half runs **from its atom to the midpoint**. The first half at every atom
is a capsule at the atom end (``cap_rows`` bit ``CAP_ROUND_START``): a
hemisphere of the stick's radius there -- which, the tube covering the rest,
draws a whole sphere at the atom. That one sphere closes the joint: the other
halves' flat ends at the atom lie inside it, so the elbow is round instead of
notched by the neighbour's cut ellipse, and a free end (a carbonyl O, a
terminal N) is a dome instead of a sawn-off disc. Rounding every half drew
the same sphere once per bond at every atom: the same picture for more joint
shading (1crn's sticks pass +16-20% over flat ends, against +4-5% with one
per atom). The midpoint end stays flat: a hemisphere there
would lie inside the coaxial other half, which has the same radius, and never
be seen. A double bond's offset rods are round at the atom too, where a flat
disc would stand out of the joint as a hard-edged face. An atom drawn as
sticks with **no** bond to draw (a water, an ion, an atom whose partners are
not shown) is a zero-length stick: a sphere of the stick radius, as ChimeraX
draws it.

Each half also carries its atom's baked ambient occlusion -- the same
per-atom bake the impostor spheres get, against the atoms the sticks draw --
at the atom and the mean of its two atoms' at the midpoint, blended along the
axis (``gradient``), so a buried side chain reads as buried and there is no
step in brightness where two equally coloured halves meet.

Every consumer of ``kind="cylinders"`` geometry -- the impostor shader, the
ray tracer's sausages, GL export -- then sees the same model, and none of them
re-derives the split.
"""
from __future__ import annotations

import numpy as np

from ...geometry.primitives import CAP_ROUND_START, build_cylinders, build_spheres
from ...geometry.wireframe import valence_offsets
from ...render.scene import Geometry, SceneObject

from .common import atom_colors, representation_color, side_chain_filtered

#: An order-2 bond's cylinders carry this fraction of the single-bond radius.
_DOUBLE_RADIUS = 0.65

#: How far off the axis each cylinder of a double bond sits, in radii of the
#: single bond. Symmetric, so the pair still straddles the bond the chemistry
#: drew: two rods with daylight between them, not one fattened one.
_DOUBLE_OFFSET = 1.3

#: How much of the per-atom occlusion bake sticks take (``sticks.occlusion_strength``).
_OCCLUSION_SHARE = 0.6

#: Occluder radius (A) for an atom whose table carries none.
_DEFAULT_ATOM_RADIUS = 1.7


def _brightness(shaded: np.ndarray, plain: np.ndarray) -> np.ndarray:
    """The scalar factor the occlusion bake multiplied each colour by."""
    num = shaded[:, :3].sum(axis=1)
    den = plain[:, :3].sum(axis=1)
    return np.divide(num, den, out=np.ones_like(num), where=den > 1e-6)


def _bond_orders(ctx, bonds_all, orders_all, bonds):
    """The orders of *bonds*, a filtered subset of *bonds_all*."""
    if bonds.shape[0] == bonds_all.shape[0]:
        return orders_all
    n = int(max(bonds_all.max(), bonds.max())) + 1
    keys_all = bonds_all[:, 0].astype(np.int64) * n + bonds_all[:, 1]
    order = np.argsort(keys_all)
    keys = bonds[:, 0].astype(np.int64) * n + bonds[:, 1]
    at = np.clip(np.searchsorted(keys_all[order], keys), 0, order.size - 1)
    return orders_all[order[at]]


def build_sticks(ctx) -> list[SceneObject] | None:
    """Build the ``sticks`` scene objects for one object.

    Returns ``cylinders`` objects (impostors, the default) or ``mesh``
    objects (``set sticks.impostors false``), or ``None`` when there is
    nothing to draw.
    """
    cfg = ctx.display("sticks")
    pts = ctx.all_atom_coords
    if pts is None:
        return None
    pts = np.asarray(pts, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] == 0:
        return None
    n_atoms = pts.shape[0]

    radius = float(cfg.get("radius", 0.2)) * float(ctx.viewer.scale_factor)
    if not np.isfinite(radius) or radius <= 0.0:
        return None

    bonds = np.asarray(ctx.viewer.bond_list(), dtype=int)
    if bonds.ndim != 2 or bonds.shape[0] == 0:
        bonds = np.zeros((0, 2), dtype=int)
        orders = np.zeros(0, dtype=int)
    else:
        orders = np.asarray(ctx.viewer.bond_orders(bonds), dtype=int)
    # Validity first, so every later array stays aligned with `bonds`.
    ok = (
        (bonds[:, 0] >= 0) & (bonds[:, 0] < n_atoms)
        & (bonds[:, 1] >= 0) & (bonds[:, 1] < n_atoms)
        & (bonds[:, 0] != bonds[:, 1])
    )
    bonds, orders = bonds[ok], orders[ok]

    # Scope + visibility: the rows the representation may draw, so a bond
    # draws only when both its atoms do. An empty mask draws nothing -- it is
    # not read as "unscoped", which is the trap `drawable_rows` exists to name.
    rows = ctx.viewer.drawable_rows(ctx.rep.mask, n_atoms)
    drawn = np.ones(n_atoms, dtype=bool) if rows is None else np.asarray(rows, dtype=bool)
    if bonds.shape[0]:
        keep = drawn[bonds[:, 0]] & drawn[bonds[:, 1]]
        bonds, orders = bonds[keep], orders[keep]

    # Atoms drawn as sticks with no bond to draw: a sphere each (WP18). Asked
    # before the side-chain helper and the bond cap thin the list, so an atom
    # whose bonds those hide does not turn into a ball.
    degree = np.bincount(bonds.reshape(-1), minlength=n_atoms) if bonds.size else np.zeros(n_atoms, int)
    lonely = np.flatnonzero(drawn & (degree == 0))

    if bonds.shape[0]:
        filtered = side_chain_filtered(ctx, bonds)
        if filtered.shape[0] != bonds.shape[0]:
            orders = _bond_orders(ctx, bonds, orders, filtered)
            bonds = filtered

    max_bonds = int(cfg.get("max_bonds", 20000) or 0)
    if max_bonds > 0 and bonds.shape[0] > max_bonds:
        step = max(1, bonds.shape[0] // max_bonds)
        bonds = bonds[::step]
        orders = orders[::step]

    if bonds.shape[0]:
        length = np.linalg.norm(pts[bonds[:, 1]] - pts[bonds[:, 0]], axis=1)
        alive = np.isfinite(length) & (length > 1e-5)
        bonds, orders = bonds[alive], orders[alive]
    if bonds.shape[0] == 0 and lonely.size == 0:
        return None

    colors = atom_colors(ctx, n_atoms)
    override = representation_color(ctx, "stick")
    if override is not None:
        colors = np.array(np.broadcast_to(override, colors.shape), dtype=float)

    # The per-atom bake, over the atoms the sticks draw (WP18).
    used = np.unique(np.concatenate([bonds.reshape(-1), lonely])).astype(np.intp)
    factor = np.ones(n_atoms, dtype=float)
    occ_atom = None
    if used.size:
        atoms = ctx.atoms
        radii = None
        if atoms is not None and "radius" in (atoms.dtype.names or ()):
            radii = np.asarray(atoms["radius"], dtype=float)[used]
        if radii is None or radii.shape[0] != used.size or not np.all(radii > 0):
            radii = np.full(used.size, _DEFAULT_ATOM_RADIUS)
        radii = radii * float(ctx.viewer.scale_factor)
        shaded, occ = ctx.atom_occlusion(pts[used], colors[used], radii)
        if occ is not None and np.asarray(occ).shape[0] == used.size:
            occ_atom = np.zeros(n_atoms, dtype=float)
            # The spheres' bake at a share of its strength. A space-fill shows
            # only its surface atoms, which the bake leaves light; sticks show
            # the core through their gaps, and at full strength a buried side
            # chain on a black background went dark enough to vanish (148L:
            # core 0.51 of the surface's brightness; 0.76 at this share).
            share = float(np.clip(cfg.get("occlusion_strength", _OCCLUSION_SHARE), 0.0, 1.0))
            occ_atom[used] = share * np.asarray(occ, dtype=float).reshape(-1)
            factor[used] = 1.0 - share * (
                1.0 - _brightness(np.asarray(shaded, dtype=float), colors[used]))

    def _halves(a_idx, b_idx, offset=None):
        """Both halves of each bond, each from its atom to the midpoint."""
        a, b = pts[a_idx], pts[b_idx]
        if offset is not None:
            a, b = a + offset, b + offset
        mid = 0.5 * (a + b)
        k = a_idx.shape[0]
        starts = np.empty((2 * k, 3))
        starts[0::2], starts[1::2] = a, b
        ends = np.repeat(mid, 2, axis=0)
        atom = np.empty(2 * k, dtype=np.intp)
        atom[0::2], atom[1::2] = a_idx, b_idx
        f_mid = np.repeat(0.5 * (factor[a_idx] + factor[b_idx]), 2)
        c_start = colors[atom].copy()
        c_end = colors[atom].copy()
        c_start[:, :3] *= factor[atom][:, None]
        c_end[:, :3] *= f_mid[:, None]
        occ = None
        if occ_atom is not None:
            occ = np.empty((2 * k, 2))
            occ[:, 0] = occ_atom[atom]
            occ[:, 1] = np.repeat(0.5 * (occ_atom[a_idx] + occ_atom[b_idx]), 2)
        return starts, ends, c_start, c_end, occ, atom

    def _cyl_object(starts_, ends_, cs_, ce_, occ_, radius_, id_, caps_):
        cols = np.empty((2 * starts_.shape[0], 4))
        cols[0::2], cols[1::2] = cs_, ce_
        occlusion = None
        if occ_ is not None:
            occlusion = occ_.reshape(-1, 1).astype(np.float32)
        geom = Geometry(
            kind="cylinders",
            positions=np.stack([starts_, ends_], axis=1).reshape(-1, 3).astype(np.float32, copy=False),
            colors=np.clip(cols, 0.0, 1.0).astype(np.float32, copy=False),
            occlusion=occlusion,
            meta={"radius": radius_, "cap_style": "round_start", "cap_rows": caps_,
                  "gradient": True},
        )
        return SceneObject(id=id_, geometry=geom, render_mode="opaque")

    # The halves, plus a zero-length stick -- a sphere -- per lonely atom.
    # Instance layout is the packer's: consecutive (start, end) rows, and
    # colours **per endpoint row** -- `pack_geometry` validates every vector
    # field against the positions row count, which is also why a double
    # bond's thinner cylinders go out as their own scene object below rather
    # than as per-instance radii.
    starts, ends, c_start, c_end, occ, atom = _halves(bonds[:, 0], bonds[:, 1])
    # One round start per atom: a single sphere closes the joint, and the
    # other halves' flat ends at the atom lie inside it. Rounding every half
    # drew the same sphere once per bond at every atom -- the same picture
    # for 2-4x the joint's shading work (+20% of a sticks frame, measured).
    caps = np.zeros(atom.size, dtype=np.int64)
    if atom.size:
        _, first = np.unique(atom, return_index=True)
        caps[first] = CAP_ROUND_START
    if lonely.size:
        lc = colors[lonely].copy()
        lc[:, :3] *= factor[lonely][:, None]
        starts = np.vstack([starts, pts[lonely]])
        ends = np.vstack([ends, pts[lonely]])
        c_start = np.vstack([c_start, lc])
        c_end = np.vstack([c_end, lc])
        if occ is not None:
            lo = np.repeat(occ_atom[lonely][:, None], 2, axis=1)
            occ = np.vstack([occ, lo])
        caps = np.concatenate([caps, np.full(lonely.size, CAP_ROUND_START, dtype=np.int64)])
    objects = [_cyl_object(starts, ends, c_start, c_end, occ, radius, "sticks", caps)]

    # Orders: the extra cylinders of a double bond, beside the first.
    # `valence_offsets` knows the direction -- towards the rest of the
    # molecule, so the pair sits inside a ring and reads as Kekule -- asked
    # here for a direction and scaled to the clearance the radius wants.
    # They carry their own scene object so the packer's one-radius-per-object
    # meta gives them the reduced radius a double bond draws at.
    doubles = np.flatnonzero(orders >= 2)
    if doubles.size:
        unit = np.asarray(valence_offsets(pts, bonds, orders, size=1.0), dtype=float)
        norm = np.linalg.norm(unit, axis=1)
        unit = np.divide(unit, norm[:, None], out=np.zeros_like(unit), where=norm[:, None] > 1e-9)
        r2 = radius * _DOUBLE_RADIUS
        off = unit[doubles] * (_DOUBLE_OFFSET * r2)
        es, ee, ecs, ece, eocc, _atom = _halves(bonds[doubles, 0], bonds[doubles, 1], off)
        # Every offset rod's atom end is a point of its own: each is round.
        objects.append(_cyl_object(es, ee, ecs, ece, eocc, r2, "sticks_double",
                                   np.full(es.shape[0], CAP_ROUND_START, dtype=np.int64)))

    if not bool(cfg.get("impostors", True)):
        # The tessellated fallback: the same instances swept as meshes, with
        # a sphere at every round end -- the atom -- so the mesh is the same
        # capsule model the impostor draws.
        segments = int(cfg.get("segments_circle", 12))
        mesh_objects = []
        for obj in objects:
            g = obj.geometry
            radius_ = float(g.meta["radius"])
            s_, e_ = g.positions[0::2], g.positions[1::2]
            parts = []
            mesh = build_cylinders(s_, e_, g.colors[0::2], g.colors[1::2],
                                   radius=radius_, segments_circle=segments)
            if mesh is not None:
                parts.append(mesh)
            # One ball per atom, however many halves start there.
            _, first = np.unique(np.round(s_, 5), axis=0, return_index=True)
            balls = build_spheres(s_[first], g.colors[0::2][first], radius_,
                                  segments_lat=max(6, segments // 2), segments_lon=segments)
            if balls is not None:
                parts.append(balls)
            if not parts:
                continue
            offset = 0
            verts, norms, faces, cols = [], [], [], []
            for v, n, f, c in parts:
                verts.append(v)
                norms.append(n)
                faces.append(np.asarray(f) + offset)
                cols.append(c)
                offset += v.shape[0]
            mesh_objects.append(SceneObject(
                id=obj.id,
                geometry=Geometry(kind="mesh", positions=np.vstack(verts).astype(np.float32),
                                  indices=np.vstack(faces).astype(np.int32),
                                  normals=np.vstack(norms).astype(np.float32),
                                  colors=np.vstack(cols).astype(np.float32)),
                render_mode="opaque",
            ))
        return mesh_objects or None

    return objects


__all__ = ["build_sticks"]
