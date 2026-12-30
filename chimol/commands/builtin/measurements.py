from __future__ import annotations

from collections import Counter
from itertools import combinations
from shlex import split as shlex_split

import numpy as np

from chimol.i18n import mark, tr

from ...analysis.metrics import compute_kabsch, compute_rmsd
from ..argparse2 import CommandError
from ..base import BaseCmd
from ..registry import command
from ...core.selection.types import Selection


def _is_number(text: str) -> bool:
    """Whether a command token is a bare number.

    Used to tell PyMOL's positional ``cutoff`` and ``mode`` from a selection: no
    selection expression is a bare number, so a trailing one is never ambiguous.
    """
    try:
        float(text)
    except (TypeError, ValueError):
        return False
    return True


def _dash_color():
    """The configured measurement colour, or ``None`` to take the default."""
    from ...core.settings.config import _DISPLAY_CONFIG

    value = (_DISPLAY_CONFIG.get("dash", {}) or {}).get("color")
    if value is None:
        return None
    try:
        rgba = [float(c) for c in value]
    except (TypeError, ValueError):
        return None
    if len(rgba) == 3:
        rgba.append(1.0)
    return rgba if len(rgba) == 4 else None


def _scene_scale(viewer) -> float:
    """The factor scene coordinates carry over Angstrom.

    Scene coordinates are ``(xyz - raw_center) * scale``, so any *length* read
    off them is that many times too large. Returns 1.0 rather than 0.0 for a
    missing or degenerate factor, so a caller can divide unconditionally.
    """
    try:
        scale = viewer.scale_factor
    except Exception:
        return 1.0
    return scale if scale else 1.0


def _scene_point_to_world(viewer, object_id, point) -> np.ndarray:
    """Undo ``(xyz - raw_center) * scale`` for one point.

    ``_resolve_selection_to_atom`` hands back a **scene** coordinate, because
    that is the array it looks the atom up in. A measurement needs the world
    one twice over: the reported length is in Angstrom, and
    ``Viewer._update_measurements`` transforms whatever it is given *into*
    scene space unless told not to -- so a scene coordinate stored as a
    measurement position is scaled and centred a second time and the dashes are
    drawn nowhere near the atoms.

    Returns the point unchanged when the object's centre is unknown, which is
    the same thing the renderer's transform does in that case.
    """
    arr = np.asarray(point, dtype=float).reshape(3)
    centre = None
    getter = getattr(viewer, "object_raw_center", None)
    if callable(getter):
        try:
            centre = getter(object_id)
        except Exception:
            centre = None
    if centre is None:
        return arr
    try:
        centre = np.asarray(centre, dtype=float).reshape(3)
    except Exception:
        return arr
    return arr / _scene_scale(viewer) + centre


def _scene_transform(viewer, object_id, rotation, translation) -> np.ndarray:
    """Express an Angstrom-space rigid transform in the renderer's scene units.

    Scene coordinates are ``(xyz - raw_center) * scale``, so the atom-space map
    ``x -> R x + t`` reads ``y -> R y + ((R - I) c + t) * scale`` on them.
    Dropping the ``(R - I) c`` term rotates the picture about the molecule's own
    centre while the fit rotated the atoms about the coordinate origin, which
    leaves the two arrays tens of Angstrom apart on any rotation.

    Parameters
    ----------
    viewer : object
        The viewer holding the object.
    object_id : str
        Object the transform will be applied to.
    rotation : (3, 3) ndarray
        Rotation acting on Angstrom column vectors.
    translation : (3,) ndarray
        Translation in Angstrom, applied after the rotation.

    Returns
    -------
    numpy.ndarray
        The ``(3,)`` translation to pass to ``apply_transform_to_object``.
    """
    scale = viewer.scale_factor
    trans = np.asarray(translation, dtype=float).reshape(3)
    centre = None
    getter = getattr(viewer, "object_raw_center", None)
    if callable(getter):
        centre = getter(object_id)
    if centre is None:
        return trans * scale
    centre = np.asarray(centre, dtype=float).reshape(3)
    return (rotation @ centre - centre + trans) * scale


class MeasurementMixin(BaseCmd):
    """Measurements, frames, and geometric helpers."""

    def _add_measurement(self, viewer, name: str, kind: str, positions, label: str):
        """The viewer owns the store; this is the group's shorthand for it."""
        return viewer.add_measurement(name, kind, positions, label)

    # ------------------------------------------------------------------ #
    # Frames (per-object trajectory stepping; timeline `frame` lives in
    # AnimationMixin and wins the command name via MRO)
    # ------------------------------------------------------------------ #
    @command("frame_next")
    def frame_next(self) -> None:
        """Step the active object to its next trajectory frame."""
        self._cmd_frame_step(1)

    @command("frame_prev")
    def frame_prev(self) -> None:
        """Step the active object to its previous trajectory frame."""
        self._cmd_frame_step(-1)

    def _cmd_frame_step(self, delta: int) -> None:
        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return

        try:
            obj_id = viewer.get_active_object_id()
        except Exception:
            obj_id = None
        if obj_id is None:
            self._emit_error(tr("No active object for frame control"))
            return

        try:
            n_frames = viewer.get_frame_count(obj_id)
        except Exception:
            n_frames = 0
        if n_frames <= 0:
            self._emit_error(tr("Active object has no frames"))
            return

        try:
            current = viewer.get_active_frame_index(obj_id)
        except Exception:
            current = 0

        idx = current + int(delta)
        if idx < 0:
            idx = 0
        if idx >= n_frames:
            idx = n_frames - 1

        try:
            viewer.set_active_frame(idx, object_id=obj_id)
        except Exception:
            return

        self._emit_message(tr("Frame: {value}/{n_frames}").format(value=idx + 1, n_frames=n_frames))

    # ------------------------------------------------------------------ #
    # Measurements
    # ------------------------------------------------------------------ #
    @command("measurement", echo=False)
    def measurement(self, name: str = "", action: str = "toggle") -> "list[dict] | None":
        """Switch a measurement on or off, or delete it.

        A `distance` **is an object** in PyMOL -- it has a name, a row in the
        object list and an on/off switch. chimol drew them into the scene and
        listed them nowhere, so one could only be removed, and only by knowing
        its name. They are listed under `sele` now, and this is what their row
        runs.

        Parameters
        ----------
        name : str
            The measurement. Omitted, the current ones are listed.
        action : str, optional
            ``toggle`` (the default), ``on``/``show``, ``off``/``hide`` or
            ``delete``.
        """
        _window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        current = dict(viewer.measurements or {})
        wanted = str(name).strip()
        if not wanted:
            if not current:
                self._emit_message(tr("no measurements"))
                return []
            for key in sorted(current):
                entry = current[key] or {}
                state = "on" if entry.get("visible", True) else "off"
                self._emit_message(f"  {key}  {entry.get('kind', '')}  {state}")
            return [{"name": key, "kind": str((current[key] or {}).get("kind", "")),
                     "visible": bool((current[key] or {}).get("visible", True))}
                    for key in sorted(current)]
        if wanted not in current:
            self._emit_error(tr("measurement: no measurement called {wanted!r}").format(wanted=wanted))
            return

        verb = str(action).strip().lower() or "toggle"
        if verb in ("delete", "remove"):
            current.pop(wanted, None)
        else:
            entry = dict(current[wanted] or {})
            if verb in ("on", "show", "1", "true"):
                entry["visible"] = True
            elif verb in ("off", "hide", "0", "false"):
                entry["visible"] = False
            else:
                entry["visible"] = not bool(entry.get("visible", True))
            current[wanted] = entry
        viewer.measurements = current
        viewer.update_view()

    def _world_atom(self, viewer, selection: str) -> np.ndarray:
        """World coordinates of the one atom *selection* names (PyMOL's ``get_*`` rule)."""
        object_id, _name, _res, _atom, point = self._resolve_selection_to_atom(viewer, str(selection))
        return _scene_point_to_world(viewer, object_id, point)

    def _world_atoms(self, selections) -> list[np.ndarray] | None:
        _window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return None
        try:
            return [self._world_atom(viewer, one) for one in selections]
        except ValueError as exc:
            raise CommandError(str(exc)) from exc

    @command("get_distance")
    def get_distance(self, atom1: Selection = "pk1", atom2: Selection = "pk2") -> float | None:
        """Distance in Angstrom between two single-atom selections (PyMOL ``get_distance``).

        Returns the number and draws nothing -- ``distance`` is the one that
        makes a measurement object.
        """
        points = self._world_atoms((atom1, atom2))
        if points is None:
            return None
        return float(np.linalg.norm(points[0] - points[1]))

    @command("get_angle")
    def get_angle(self, atom1: Selection = "pk1", atom2: Selection = "pk2",
                  atom3: Selection = "pk3") -> float | None:
        """Angle in degrees at *atom2* (PyMOL ``get_angle``)."""
        points = self._world_atoms((atom1, atom2, atom3))
        if points is None:
            return None
        u, v = points[0] - points[1], points[2] - points[1]
        cosine = float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v)))
        return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))

    @command("get_dihedral")
    def get_dihedral(self, atom1: Selection = "pk1", atom2: Selection = "pk2",
                     atom3: Selection = "pk3", atom4: Selection = "pk4") -> float | None:
        """Dihedral in degrees, in -180..180, about the 2-3 bond (PyMOL ``get_dihedral``)."""
        points = self._world_atoms((atom1, atom2, atom3, atom4))
        if points is None:
            return None
        b0, b1, b2 = points[0] - points[1], points[2] - points[1], points[3] - points[2]
        b1 = b1 / np.linalg.norm(b1)
        v = b0 - np.dot(b0, b1) * b1
        w = b2 - np.dot(b2, b1) * b1
        return float(np.degrees(np.arctan2(np.dot(np.cross(b1, v), w), np.dot(v, w))))

    @command("distance", aliases=("dist",), echo=False)
    def distance(
        self,
        *seles: str,
        cutoff: float = -1.0,
        mode: int = 0,
        label: int = 1,
        quiet: int = 0,
        reset: int = 1,
    ) -> "float | None":
        """Measure distances between two selections.

        PyMOL's ``distance [name [, sele1 [, sele2 [, cutoff [, mode]]]]]``.

        ``mode`` decides which pairs are drawn:

        * ``0`` -- every interatomic distance inside ``cutoff``;
        * ``1`` -- only pairs that are bonded;
        * ``2`` -- **polar contacts**: donor/acceptor pairs passing the
          hydrogen-bond test in :mod:`~chimol.analysis.hbonds`;
        * ``3`` -- like ``0``, but excluding atoms within ``distance_exclusion``
          bonds of each other;
        * ``4`` -- one distance, between the two selections' centroids;
        * ``5`` / ``6`` / ``7`` -- **pi interactions**: both kinds, ring-ring
          stacking only, or cation-ring only;
        * ``9`` -- **halogen bonds**;
        * ``10`` -- **salt bridges**.

        Modes 0, 1 and 3 measure between *atoms* and can produce a great many
        lines; ``2`` is the one the presets and the **A ▸ find** menu use. The
        interaction modes have criteria of their own and ignore ``cutoff`` --
        see :mod:`~chimol.analysis.interactions`.

        With one atom on each side and no mode, this is the two-atom measurement
        it has always been -- so ``distance 14/CA, 29/CA`` is unchanged.

        Parameters
        ----------
        *seles : str
            ``[name,] sele1, sele2 [, cutoff [, mode]]``. Trailing numbers are
            read as ``cutoff`` then ``mode``, which is how PyMOL's positional
            form spells them.
        cutoff : float, optional
            Longest distance drawn. Negative means "let the mode decide": the
            hydrogen-bond criteria for mode 2, and 4 Å for the contact modes,
            where PyMOL's own default of *everything* is never what is wanted.
        mode : int, optional
            As above.
        label : int, optional
            0 draws the dashes without their numbers, which is what the presets
            do -- a hundred labelled contacts is unreadable.
        quiet : int, optional
            1 suppresses the summary line. Accepted for PyMOL compatibility.
        reset : int, optional
            Accepted for PyMOL compatibility; a named measurement is always
            replaced here, never appended to.
        """
        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return

        args = [str(a).strip() for a in seles if str(a).strip()]
        if not args:
            self._emit_error(tr("Usage: distance sele1, sele2"))
            return

        # PyMOL takes cutoff and mode positionally, after the two selections. A
        # selection is never a bare number, so trailing numbers are unambiguous.
        trailing: list[float] = []
        while len(args) > 2 and _is_number(args[-1]) and len(trailing) < 2:
            trailing.insert(0, float(args.pop()))
        if trailing:
            cutoff = trailing[0]
            if len(trailing) > 1:
                mode = int(trailing[1])

        try:
            meas_name, sele_parts = self._parse_measurement_selections(
                args, expected_count=2, cmd="distance"
            )
        except ValueError as exc:
            self._emit_error(str(exc))
            return

        sele1, sele2 = sele_parts

        if int(mode) != 0 or self._selection_is_multi_atom(viewer, sele1, sele2):
            return self._distance_set(
                viewer, meas_name, sele1, sele2,
                cutoff=float(cutoff), mode=int(mode),
                label=bool(label), quiet=bool(quiet),
            )

        try:
            obj1_id, obj1_name, res_i, atom1, p1 = self._resolve_selection_to_atom(
                viewer, sele1
            )
            obj2_id, obj2_name, res_j, atom2, p2 = self._resolve_selection_to_atom(
                viewer, sele2
            )
        except ValueError as exc:
            self._emit_error(str(exc))
            return

        try:
            # World coordinates, not the scene ones the lookup returns -- see
            # `_scene_point_to_world`. Both the reported length and the stored
            # positions need them: this printed 258.450 for a 25.845 A CA-CA
            # pair (`_scale_factor` is 10) and drew its dashes in a corner of
            # the scene, because the renderer scales and centres the positions
            # it is given a second time.
            v1 = _scene_point_to_world(viewer, obj1_id, p1)
            v2 = _scene_point_to_world(viewer, obj2_id, p2)
        except Exception:
            self._emit_error(tr("Could not compute distance (no coordinates)"))
            return

        if v1.shape[0] != 3 or v2.shape[0] != 3:
            self._emit_error(tr("Could not compute distance (invalid coordinates)"))
            return

        try:
            dist = float(np.linalg.norm(v1 - v2))
        except Exception:
            self._emit_error(tr("Could not compute distance (no coordinates)"))
            return

        label1 = f"{obj1_name} res {res_i + 1}"
        if atom1:
            label1 += f" and name {atom1}"
        label2 = f"{obj2_name} res {res_j + 1}"
        if atom2:
            label2 += f" and name {atom2}"

        prefix = "distance "
        if meas_name:
            prefix += f"{meas_name} "

        dist_val = f"{dist:.3f}"
        self._emit_message(f"{prefix}{label1} - {label2}: {dist_val}")

        positions = np.array([v1, v2])
        self._add_measurement(viewer, meas_name, "distance", positions, dist_val)
        return dist

    # ------------------------------------------------------------------ #
    # Distance *sets*: many pairs at once (PyMOL's `dist ... mode=N`)
    # ------------------------------------------------------------------ #

    @staticmethod
    def _padded(mask, n: int) -> np.ndarray:
        """A mask of length ``n``; an absent or short one reads as all-false."""
        if mask is None:
            return np.zeros(n, dtype=bool)
        mask = np.asarray(mask, dtype=bool)
        if mask.shape[0] == n:
            return mask
        out = np.zeros(n, dtype=bool)
        out[: min(n, mask.shape[0])] = mask[: min(n, mask.shape[0])]
        return out

    def _selection_is_multi_atom(self, viewer, sele1: str, sele2: str) -> bool:
        """Whether either side names more than one atom.

        ``distance 14/CA, 29/CA`` is one measurement with a readable label;
        ``distance all, all`` is a distance *set*. The two answer differently
        and the difference is decided here rather than by the user.
        """
        try:
            for expr in (sele1, sele2):
                total = sum(
                    int(np.count_nonzero(mask))
                    for _id, _name, mask in
                    self._resolve_selection_to_atom_masks(viewer, expr)
                )
                if total > 1:
                    return True
        except ValueError:
            return False
        return False

    def _distance_set(
        self, viewer, meas_name, sele1: str, sele2: str, *,
        cutoff: float, mode: int, label: bool, quiet: bool,
    ) -> "float | None":
        """Build a many-segment measurement for one of PyMOL's distance modes."""
        try:
            combined = self._combined_atom_table(viewer, sele1, sele2)
        except ValueError as exc:
            self._emit_error(str(exc))
            return
        if combined is None:
            self._emit_error(tr("distance: selection matched no atoms"))
            return
        atoms, bond_pairs, mask1, mask2, _names = combined

        try:
            positions, labels, summary = self._distance_segments(
                atoms, bond_pairs, mask1, mask2, cutoff=cutoff, mode=mode
            )
        except ValueError as exc:
            self._emit_error(str(exc))
            return

        return self._finish_distance_set(
            viewer, meas_name, positions, labels,
            label=label, quiet=quiet, summary=summary,
        )

    def _distance_segments(
        self, atoms, bond_pairs, mask1, mask2, *, cutoff: float, mode: int,
        typing=None,
    ):
        """The segments one distance mode finds, without drawing them.

        Separated from :meth:`_distance_set` because ``interchain_distances``
        runs the same mode over every pair of chains and collects the lot into
        **one** measurement -- PyMOL accumulates into a named distance object
        across calls, and chimol's named measurements replace rather than
        append, so the accumulation has to happen before the drawing.

        Returns
        -------
        tuple
            ``(positions, labels, summary)`` -- positions is ``(2N, 3)``, two
            rows per segment.

        Raises
        ------
        ValueError
            When the selections are empty for a mode that needs both sides.
        """
        from ...analysis.hbonds import HBondCriteria, find_hydrogen_bonds
        from ...core.settings.config import _DISPLAY_CONFIG

        xyz = np.asarray(atoms["xyz"], dtype=float)

        if mode == 4:
            if not mask1.any() or not mask2.any():
                raise ValueError("distance: selection matched no atoms")
            c1 = xyz[mask1].mean(axis=0)
            c2 = xyz[mask2].mean(axis=0)
            dist = float(np.linalg.norm(c1 - c2))
            return (
                np.array([c1, c2]), [f"{dist:.3f}"], f"centroids {dist:.3f}"
            )

        if mode in (5, 6, 7, 9, 10):
            return self._interaction_segments(
                atoms, bond_pairs, mask1, mask2, mode=mode
            )

        if mode == 2:
            criteria = HBondCriteria.from_config()
            bonds = find_hydrogen_bonds(
                atoms, bond_pairs, mask1, mask2, criteria=criteria,
                cutoff=cutoff if cutoff >= 0 else None, typing=typing,
            )
            if criteria.from_proton:
                # PyMOL draws from the proton when there is a real one; a
                # virtual hydrogen is not a place in the file, so those still
                # start at the donor.
                starts = np.array([
                    b.hydrogen_xyz if b.hydrogen is not None else xyz[b.donor]
                    for b in bonds
                ]).reshape(-1, 3)
            else:
                starts = xyz[[b.donor for b in bonds]].reshape(-1, 3)
            ends = xyz[[b.acceptor for b in bonds]].reshape(-1, 3)
            pairs = np.empty((len(bonds) * 2, 3), dtype=float)
            if len(bonds):
                pairs[0::2] = starts
                pairs[1::2] = ends
            labels = [f"{b.distance:.1f}" for b in bonds]
            return pairs, labels, tr("{count} polar contacts").format(count=len(bonds))

        # Modes 0, 1 and 3: plain interatomic distances.
        exclusion = 0
        if mode == 3:
            exclusion = int(
                (_DISPLAY_CONFIG.get("measure", {}) or {}).get(
                    "distance_exclusion", 5
                )
            )
        # PyMOL's own default here is "no cutoff", which on `all, all` is every
        # pair in the structure. A contact radius is the useful reading and the
        # only one that finishes. Mode 1 needs none: it is already bounded by
        # the bond list, and every bond is well inside any contact radius.
        search = cutoff if cutoff >= 0 else (-1.0 if mode == 1 else 4.0)
        pairs_idx = self._contact_pairs(
            xyz, mask1, mask2, search, bond_pairs,
            bonds_only=(mode == 1), exclusion=exclusion,
        )
        flat = np.empty((len(pairs_idx) * 2, 3), dtype=float)
        labels = []
        for k, (i, j) in enumerate(pairs_idx):
            flat[2 * k] = xyz[i]
            flat[2 * k + 1] = xyz[j]
            labels.append(f"{float(np.linalg.norm(xyz[i] - xyz[j])):.1f}")
        return flat, labels, f"{len(pairs_idx)} distances"

    @staticmethod
    def _contact_pairs(
        xyz, mask1, mask2, cutoff: float, bond_pairs, *,
        bonds_only: bool, exclusion: int,
    ) -> list[tuple[int, int]]:
        """Index pairs within ``cutoff``, minus whatever the mode excludes."""
        from ...analysis.hbonds import neighbour_lists, within_n_bonds

        side1 = np.nonzero(mask1)[0]
        side2 = np.nonzero(mask2)[0]
        if not side1.size or not side2.size:
            return []
        if bonds_only:
            pairs = np.asarray(bond_pairs, dtype=int).reshape(-1, 2)
            keep = []
            for i, j in pairs:
                if (mask1[i] and mask2[j]) or (mask1[j] and mask2[i]):
                    d = float(np.linalg.norm(xyz[i] - xyz[j]))
                    if cutoff < 0 or d <= cutoff:
                        keep.append((int(min(i, j)), int(max(i, j))))
            return sorted(set(keep))

        from ...geometry.neighbors import ball_lists

        neighbours = (
            neighbour_lists(len(xyz), bond_pairs) if exclusion else None
        )
        # The grid, not scipy -- see `geometry/neighbors.py`.
        near = ball_lists(xyz[side1], xyz[side2], cutoff)
        seen: set[tuple[int, int]] = set()
        for local_i, i in enumerate(side1):
            for local in near[local_i]:
                j = int(side2[local])
                if i == j:
                    continue
                key = (int(min(i, j)), int(max(i, j)))
                if key in seen:
                    continue
                if neighbours is not None and within_n_bonds(
                    int(i), j, exclusion, neighbours
                ):
                    continue
                seen.add(key)
        return sorted(seen)

    #: PyMOL's distance modes for the three interaction finders, and what each
    #: one asks for. 5 is both pi kinds, which is what `pi_interactions` runs.
    _INTERACTION_MODES = {
        5: "pi",
        6: "pi-pi",
        7: "pi-cation",
        9: "halogen-bond",
        10: "salt-bridge",
    }

    #: What to call each in the summary line. Spelled out rather than an ``s``
    #: appended to the mode's key, which reported "0 pi-pis".
    _INTERACTION_NAMES = {
        "pi": mark("pi interactions"),
        "pi-pi": mark("pi-pi interactions"),
        "pi-cation": mark("pi-cation interactions"),
        "halogen-bond": mark("halogen bonds"),
        "salt-bridge": mark("salt bridges"),
    }

    def _interaction_segments(
        self, atoms, bond_pairs, mask1, mask2, *, mode: int,
    ):
        """Draw one of the three interaction finders as a distance set.

        These are separate detectors rather than variants of the polar-contact
        test, so each has its own criteria object; see
        :mod:`~chimol.analysis.interactions`, which transcribes them. A pi
        interaction ends at a **ring centre**, which is not an atom -- the
        finder returns points for that reason and they are drawn as they come.
        """
        from ...analysis.interactions import (
            find_halogen_bonds,
            find_pi_interactions,
            find_salt_bridges,
        )

        kind = self._INTERACTION_MODES[int(mode)]
        if kind == "salt-bridge":
            hits = find_salt_bridges(atoms, mask1, mask2)
        elif kind == "halogen-bond":
            hits = find_halogen_bonds(atoms, bond_pairs, mask1, mask2)
        else:
            hits = find_pi_interactions(
                atoms, bond_pairs, mask1, mask2,
                pipi=kind in ("pi", "pi-pi"),
                pication=kind in ("pi", "pi-cation"),
            )

        positions = np.empty((len(hits) * 2, 3), dtype=float)
        for index, hit in enumerate(hits):
            positions[2 * index] = hit.start
            positions[2 * index + 1] = hit.end
        labels = [f"{hit.distance:.1f}" for hit in hits]

        if kind == "pi" and hits:
            counts = Counter(hit.kind for hit in hits)
            detail = ", ".join(f"{n} {k}" for k, n in sorted(counts.items()))
            summary = tr("{count} pi interactions ({detail})").format(count=len(hits), detail=detail)
        else:
            summary = f"{len(hits)} {tr(self._INTERACTION_NAMES[kind])}"

        return positions, labels, summary

    def _finish_distance_set(
        self, viewer, meas_name, positions, labels, *,
        label: bool, quiet: bool, summary: str,
    ) -> "float | None":
        """Store a distance set and report it; the mean length, as PyMOL returns.

        A run that finds nothing **clears** a measurement of the same name
        rather than leaving the last one on screen. That is PyMOL's ``reset=1``,
        and without it the menu lies: firing *to any atoms* on a whole object
        selects nothing on the far side, finds nothing, and the previous
        entry's dashes stay put looking like the answer.
        """
        positions = np.asarray(positions, dtype=float).reshape(-1, 3)
        name = meas_name or f"dist_{len(viewer.measurements)}"

        cur = dict(viewer.measurements)
        if positions.shape[0] == 0:
            if cur.pop(name, None) is not None:
                viewer.measurements = cur
                viewer.update_view()
            if not quiet:
                self._emit_message(tr("distance {name}: {summary}").format(name=name, summary=summary))
            return

        colour = _dash_color() or [1.0, 1.0, 0.0, 1.0]
        cur[name] = {
            "kind": "dashes",
            "positions": positions,
            "label": "",
            "labels": list(labels) if label else [],
            "color": list(colour),
        }
        viewer.measurements = cur
        viewer.update_view()
        if not quiet:
            self._emit_message(tr("distance {name}: {summary}").format(name=name, summary=summary))
        lengths = np.linalg.norm(positions[0::2] - positions[1::2], axis=1)
        return float(lengths.mean())

    @command("interchain_distances")
    def interchain_distances(
        self,
        *seles: str,
        cutoff: float = -1.0,
        mode: int = 0,
        label: int = 0,
        quiet: int = 0,
        reset: int = 1,
    ) -> None:
        """Distances between every pair of chains, in one measurement.

        PyMOL's ``util.interchain_distances name, selection [, cutoff [, mode]]``
        -- what its **A ▸ find ▸ any contacts ▸ between chains** entries call.
        It runs the ordinary distance search over each pair of chains in turn
        and collects them all under one name, which is exactly the question
        "where do these chains touch": running it on the whole selection instead
        buries the interface under every contact inside each chain.

        Parameters
        ----------
        *seles : str
            ``name, selection``. A trailing number is read as ``cutoff``.
        cutoff : float, optional
            Contact radius. Negative lets the mode decide.
        mode : int, optional
            Any mode :meth:`distance` accepts; ``2`` gives interchain polar
            contacts, which is the other entry PyMOL's menu offers.
        label, quiet, reset : int, optional
            As for :meth:`distance`.
        """
        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return

        args = [str(a).strip() for a in seles if str(a).strip()]
        trailing: list[float] = []
        while len(args) > 2 and _is_number(args[-1]) and len(trailing) < 2:
            trailing.insert(0, float(args.pop()))
        if trailing:
            cutoff = trailing[0]
            if len(trailing) > 1:
                mode = int(trailing[1])
        if len(args) == 1:
            args = [args[0], "all"]
        if len(args) != 2:
            self._emit_error(
                tr("Usage: interchain_distances name, selection [, cutoff [, mode]]")
            )
            return

        meas_name, selection = args
        try:
            combined = self._combined_atom_table(viewer, selection, selection)
        except ValueError as exc:
            self._emit_error(str(exc))
            return
        if combined is None:
            self._emit_error(tr("interchain_distances: selection matched no atoms"))
            return
        atoms, bond_pairs, mask, _mask2, _names = combined

        chains = np.char.strip(np.asarray(atoms["chain"]).astype(str))
        present = sorted({c for c in chains[mask] if c})
        if len(present) < 2:
            self._emit_message(
                tr("interchain_distances: {selection} spans one chain; nothing to compare").format(selection=selection)
            )
            self._finish_distance_set(
                viewer, meas_name, np.empty((0, 3)), [],
                label=bool(label), quiet=True, summary="one chain",
            )
            return

        # Type the molecule once. The polar-contact search does it per call,
        # and over 28 chain pairs of a 17784-atom structure that is 28 passes
        # over every atom for an answer that cannot change between them:
        # measured 5.4 s, against 1.7 s for the plain contact search.
        typing = None
        if int(mode) == 2:
            from ...analysis.hbonds import type_atoms

            typing = type_atoms(atoms, bond_pairs)

        blocks: list[np.ndarray] = []
        labels: list[str] = []
        for first, second in combinations(present, 2):
            side1 = mask & (chains == first)
            side2 = mask & (chains == second)
            if not side1.any() or not side2.any():
                continue
            try:
                positions, pair_labels, _summary = self._distance_segments(
                    atoms, bond_pairs, side1, side2,
                    cutoff=float(cutoff), mode=int(mode), typing=typing,
                )
            except ValueError:
                continue
            if len(positions):
                blocks.append(np.asarray(positions, dtype=float))
                labels.extend(pair_labels)

        merged = (
            np.concatenate(blocks) if blocks else np.empty((0, 3), dtype=float)
        )
        pairs = len(present) * (len(present) - 1) // 2
        self._finish_distance_set(
            viewer, meas_name, merged, labels,
            label=bool(label), quiet=bool(quiet),
            summary=(
                f"{merged.shape[0] // 2} contacts over {pairs} chain pairs "
                f"({', '.join(present)})"
            ),
        )

    @command("pi_interactions")
    def pi_interactions(
        self,
        *seles: str,
        label: int = 0,
        quiet: int = 0,
        reset: int = 1,
    ) -> None:
        """Find ring stacking and cation-ring contacts.

        PyMOL's ``pi_interactions name, sele1 [, sele2]``, which is what its
        **A ▸ find ▸ pi interactions ▸ all** entry calls -- the same finder as
        ``distance ..., mode=5``, under the name PyMOL gives it. With one
        selection both sides are that selection, so ``pi_interactions pi, all``
        answers "what stacks against what in this structure".

        Parameters
        ----------
        *seles : str
            ``[name,] sele1 [, sele2]``.
        label : int, optional
            1 writes the distance on each dash. Off by default: a stacking
            distance between two ring *centres* is rarely the number wanted,
            and a nucleic structure produces dozens of them.
        quiet : int, optional
            1 suppresses the summary line.
        reset : int, optional
            Accepted for PyMOL compatibility; a named measurement is always
            replaced here.
        """
        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return

        args = [str(a).strip() for a in seles if str(a).strip()]
        if not args:
            self._emit_error(tr("Usage: pi_interactions name, sele1 [, sele2]"))
            return
        if len(args) == 1:
            args = [args[0], "all"]
        if len(args) == 2:
            # One selection means "within it", which is `same` in PyMOL's menu.
            args = [args[0], args[1], args[1]]

        try:
            meas_name, sele_parts = self._parse_measurement_selections(
                args, expected_count=2, cmd="pi_interactions"
            )
        except ValueError as exc:
            self._emit_error(str(exc))
            return

        self._distance_set(
            viewer, meas_name, sele_parts[0], sele_parts[1],
            cutoff=-1.0, mode=5, label=bool(label), quiet=bool(quiet),
        )

    @command("angle", echo=False)
    def angle(self, *seles: str) -> "float | None":
        """Measure the angle over three selections."""
        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return

        args = list(seles)
        if not args:
            self._emit_error(tr("Usage: angle sele1, sele2, sele3"))
            return

        try:
            meas_name, sele_parts = self._parse_measurement_selections(
                args, expected_count=3, cmd="angle"
            )
        except ValueError as exc:
            self._emit_error(str(exc))
            return

        try:
            obj1_id, obj1_name, res_i, atom1, p1 = self._resolve_selection_to_atom(
                viewer, sele_parts[0]
            )
            obj2_id, obj2_name, res_j, atom2, p2 = self._resolve_selection_to_atom(
                viewer, sele_parts[1]
            )
            obj3_id, obj3_name, res_k, atom3, p3 = self._resolve_selection_to_atom(
                viewer, sele_parts[2]
            )
        except ValueError as exc:
            self._emit_error(str(exc))
            return

        try:
            # World coordinates -- the angle itself is scale-invariant and was
            # right either way, but the vertices are *stored* as the
            # measurement's positions and the renderer transforms them into
            # scene space, so scene coordinates would draw the marker in the
            # wrong place. See `_scene_point_to_world`.
            v1 = _scene_point_to_world(viewer, obj1_id, p1)
            v2 = _scene_point_to_world(viewer, obj2_id, p2)
            v3 = _scene_point_to_world(viewer, obj3_id, p3)
        except Exception:
            self._emit_error(tr("Could not compute angle (no coordinates)"))
            return

        if v1.shape[0] != 3 or v2.shape[0] != 3 or v3.shape[0] != 3:
            self._emit_error(tr("Could not compute angle (invalid coordinates)"))
            return

        try:
            a = v1 - v2
            b = v3 - v2
            n1 = float(np.linalg.norm(a))
            n2 = float(np.linalg.norm(b))
            if n1 <= 0.0 or n2 <= 0.0:
                self._emit_error(tr("Could not compute angle (degenerate geometry)"))
                return
            cos_theta = float(np.dot(a, b) / (n1 * n2))
            if cos_theta > 1.0:
                cos_theta = 1.0
            if cos_theta < -1.0:
                cos_theta = -1.0
            value = float(np.degrees(np.arccos(cos_theta)))
        except Exception:
            self._emit_error(tr("Could not compute angle (no coordinates)"))
            return

        label1 = f"{obj1_name} res {res_i + 1}"
        if atom1:
            label1 += f" and name {atom1}"
        label2 = f"{obj2_name} res {res_j + 1}"
        if atom2:
            label2 += f" and name {atom2}"
        label3 = f"{obj3_name} res {res_k + 1}"
        if atom3:
            label3 += f" and name {atom3}"

        prefix = "angle "
        if meas_name:
            prefix += f"{meas_name} "

        val_str = f"{value:.3f}"
        self._emit_message(
            f"{prefix}{label1} - {label2} - {label3}: {val_str}"
        )

        positions = np.array([v1, v2, v3])
        self._add_measurement(viewer, meas_name, "angle", positions, val_str)
        return value

    @command("dihedral", echo=False)
    def dihedral(self, *seles: str) -> "float | None":
        """Measure the dihedral over four selections."""
        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return

        args = list(seles)
        if not args:
            self._emit_error(tr("Usage: dihedral sele1, sele2, sele3, sele4"))
            return

        try:
            meas_name, sele_parts = self._parse_measurement_selections(
                args, expected_count=4, cmd="dihedral"
            )
        except ValueError as exc:
            self._emit_error(str(exc))
            return

        try:
            obj1_id, obj1_name, res_i, atom1, p1 = self._resolve_selection_to_atom(
                viewer, sele_parts[0]
            )
            obj2_id, obj2_name, res_j, atom2, p2 = self._resolve_selection_to_atom(
                viewer, sele_parts[1]
            )
            obj3_id, obj3_name, res_k, atom3, p3 = self._resolve_selection_to_atom(
                viewer, sele_parts[2]
            )
            obj4_id, obj4_name, res_l, atom4, p4 = self._resolve_selection_to_atom(
                viewer, sele_parts[3]
            )
        except ValueError as exc:
            self._emit_error(str(exc))
            return

        try:
            # World coordinates, for the same reason as `angle` above: the
            # torsion is scale-invariant, its drawn vertices are not.
            v1 = _scene_point_to_world(viewer, obj1_id, p1)
            v2 = _scene_point_to_world(viewer, obj2_id, p2)
            v3 = _scene_point_to_world(viewer, obj3_id, p3)
            v4 = _scene_point_to_world(viewer, obj4_id, p4)
        except Exception:
            self._emit_error(tr("Could not compute dihedral (no coordinates)"))
            return

        if (
            v1.shape[0] != 3
            or v2.shape[0] != 3
            or v3.shape[0] != 3
            or v4.shape[0] != 3
        ):
            self._emit_error(tr("Could not compute dihedral (invalid coordinates)"))
            return

        try:
            b0 = v2 - v1
            b1 = v3 - v2
            b2 = v4 - v3

            n1 = np.cross(b0, b1)
            n2 = np.cross(b1, b2)
            if np.linalg.norm(n1) <= 0.0 or np.linalg.norm(n2) <= 0.0:
                self._emit_error(tr("Could not compute dihedral (degenerate geometry)"))
                return

            n1_u = n1 / np.linalg.norm(n1)
            n2_u = n2 / np.linalg.norm(n2)
            b1_u = b1 / np.linalg.norm(b1) if np.linalg.norm(b1) > 0.0 else b1

            m1 = np.cross(n1_u, b1_u)
            x = float(np.dot(n1_u, n2_u))
            y = float(np.dot(m1, n2_u))
            value = float(np.degrees(np.arctan2(y, x)))
        except Exception:
            self._emit_error(tr("Could not compute dihedral (no coordinates)"))
            return

        label1 = f"{obj1_name} res {res_i + 1}"
        if atom1:
            label1 += f" and name {atom1}"
        label2 = f"{obj2_name} res {res_j + 1}"
        if atom2:
            label2 += f" and name {atom2}"
        label3 = f"{obj3_name} res {res_k + 1}"
        if atom3:
            label3 += f" and name {atom3}"
        label4 = f"{obj4_name} res {res_l + 1}"
        if atom4:
            label4 += f" and name {atom4}"

        prefix = "dihedral "
        if meas_name:
            prefix += f"{meas_name} "

        val_str = f"{value:.3f}"
        self._emit_message(
            prefix + f"{label1} - {label2} - {label3} - {label4}: {val_str}"
        )

        positions = np.array([v1, v2, v3, v4])
        self._add_measurement(viewer, meas_name, "dihedral", positions, val_str)
        return value

    # ------------------------------------------------------------------ #
    # RMS / Align
    # ------------------------------------------------------------------ #
    @command("rms", aliases=("rms_cur",))
    def rms(self, *seles: str) -> None:
        """Report the RMSD between two selections (no superposition)."""
        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return

        args = list(seles)
        if not args:
            self._emit_error(tr("Usage: rms mobile_selection, target_selection"))
            return

        try:
            _, parts = self._parse_measurement_selections(
                args, expected_count=2, cmd="rms"
            )
        except ValueError as exc:
            self._emit_error(str(exc))
            return

        mobile_expr, target_expr = parts

        ca_mobile = self._selection_requests_ca_only(mobile_expr)
        ca_target = self._selection_requests_ca_only(target_expr)
        use_ca = ca_mobile and ca_target

        try:
            mob_obj, mob_name, mob_indices = self._resolve_selection_to_residue_indices(
                viewer, mobile_expr
            )
            tgt_obj, tgt_name, tgt_indices = self._resolve_selection_to_residue_indices(
                viewer, target_expr
            )
        except ValueError as exc:
            self._emit_error(str(exc))
            return

        try:
            if use_ca:
                mob_coords = viewer.get_residue_positions(
                    mob_indices if mob_indices else None, object_id=mob_obj
                )
                tgt_coords = viewer.get_residue_positions(
                    tgt_indices if tgt_indices else None, object_id=tgt_obj
                )
            else:
                mob_coords = self._gather_atom_coords_for_residues(
                    viewer,
                    mob_obj,
                    mob_name,
                    mob_indices if mob_indices else None,
                )
                tgt_coords = self._gather_atom_coords_for_residues(
                    viewer,
                    tgt_obj,
                    tgt_name,
                    tgt_indices if tgt_indices else None,
                )
        except Exception as exc:
            self._emit_error(tr("Failed to access coordinates for RMSD: {exc}").format(exc=exc))
            return

        if mob_coords.size == 0 or tgt_coords.size == 0:
            self._emit_error(tr("Selections must contain at least one coordinate"))
            return

        # Paired by residue identity, exactly as `align` and `super` are. This
        # had its own copy of the truncate-to-the-shorter bug: `count = min(...)`
        # then `[:count]` on both, so a fragment offset from its parent was
        # measured residue-against-the-wrong-residue. On a 131-residue piece cut
        # from 148L -- whose RMSD against its own parent is zero -- that
        # reported 20.5 A.
        #
        pairs = self._pair_residues(
            viewer, mob_obj, mob_indices or [], tgt_obj, tgt_indices or []
        )
        if pairs is not None and len(pairs[0]) >= 1:
            mob_rows, tgt_rows, _how = pairs
            if use_ca:
                mob_coords = mob_coords[mob_rows]
                tgt_coords = tgt_coords[tgt_rows]
            else:
                # All-atom: pair the residues, then pair the *atoms inside each
                # paired residue by name*. Two structures need not carry the
                # same atoms per residue -- a missing side chain, an alternate
                # location, added hydrogens -- so lining up two flat atom lists
                # by position is wrong for the same reason lining up residues
                # was, only harder to notice.
                matched = self._paired_atom_coords(
                    viewer, mob_obj, mob_indices or [], mob_rows,
                    tgt_obj, tgt_indices or [], tgt_rows,
                )
                if matched is not None:
                    mob_coords, tgt_coords = matched

        count = min(mob_coords.shape[0], tgt_coords.shape[0])
        if count <= 0:
            self._emit_error(tr("Selections did not yield matching coordinate counts"))
            return

        mob_coords = mob_coords[:count]
        tgt_coords = tgt_coords[:count]

        try:
            rmsd = compute_rmsd(mob_coords, tgt_coords)
        except ValueError as exc:
            self._emit_error(str(exc))
            return

        # Those coordinates are the renderer's, in scene units. RMSD is a length
        # and scales with them, so without this the number came out ten times too
        # large -- with an Angstrom sign on it, and disagreeing with `align`,
        # which reads the atom array.
        scale = viewer.scale_factor
        if scale:
            rmsd = rmsd / scale

        if use_ca:
            msg = tr("RMSD between {mobile} and {target} over {count} CA atoms: "
                     "{rmsd:.3f} Å").format(mobile=mob_name, target=tgt_name, count=count, rmsd=rmsd)
        else:
            msg = tr("RMSD between {mobile} and {target} over {count} atoms: "
                     "{rmsd:.3f} Å").format(mobile=mob_name, target=tgt_name, count=count, rmsd=rmsd)
        self._emit_message(msg)

    @command("align")
    def align(
        self, mobile: str = "", target: str = "", cutoff: float = 2.0, cycles: int = 5
    ) -> None:
        """Superpose ``mobile`` onto ``target`` with iterative outlier rejection."""
        self._align_or_super(mobile, target, cutoff, cycles, cmd="align")

    @command("pair_fit")
    def pair_fit(self, *selections: str) -> None:
        """Superpose on explicitly matched atom pairs (PyMOL ``pair_fit``).

        ``pair_fit mobile_sel, target_sel [, mobile_sel, target_sel ...]`` fits the
        first selection of each pair onto the second, matching atoms **in order**
        within each pair. That is the difference from ``align``, which finds its
        own correspondence: here you state it, which is what you want when the two
        structures are not the same sequence, or when only a few atoms should
        drive the fit.

        Every selection contributes to one least-squares fit, so several pairs can
        be given to pin down a superposition that one would leave ambiguous.

        Examples
        --------
        ``pair_fit mobile and resi 10-25 and name CA, ref and resi 22-37 and name CA``
        """
        _, viewer = self._require_window_and_viewer()
        if viewer is None:
            return

        expressions = [str(s).strip() for s in selections if str(s).strip()]
        if len(expressions) < 2:
            self._emit_error(
                tr("Usage: pair_fit mobile_sel, target_sel [, mobile_sel, target_sel ...]")
            )
            return
        if len(expressions) % 2:
            self._emit_error(
                tr("pair_fit: selections come in pairs, so an even number is needed (got {n_expressions})").format(n_expressions=len(expressions))
            )
            return

        mobile_object: str | None = None
        mobile_points: list[np.ndarray] = []
        target_points: list[np.ndarray] = []

        for index in range(0, len(expressions), 2):
            mobile_expr, target_expr = expressions[index], expressions[index + 1]
            try:
                mob_id, mob_xyz = self._selection_coordinates(viewer, mobile_expr)
                _, tgt_xyz = self._selection_coordinates(viewer, target_expr)
            except ValueError as exc:
                self._emit_error(tr("pair_fit: {exc}").format(exc=exc))
                return

            if mob_xyz.shape[0] != tgt_xyz.shape[0]:
                self._emit_error(
                    tr("pair_fit: '{mobile_expr}' has {shape} atoms but '{target_expr}' has {shape2} -- pairs are matched in order, so the counts must agree").format(mobile_expr=mobile_expr, shape=mob_xyz.shape[0], target_expr=target_expr, shape2=tgt_xyz.shape[0])
                )
                return

            if mobile_object is None:
                mobile_object = mob_id
            elif mob_id != mobile_object:
                # All the mobile selections move together, so they must name one
                # object; otherwise the fit would be applied to only one of them.
                self._emit_error(
                    tr("pair_fit: every mobile selection must be in the same object")
                )
                return

            mobile_points.append(mob_xyz)
            target_points.append(tgt_xyz)

        mobile = np.vstack(mobile_points)
        target = np.vstack(target_points)
        if mobile.shape[0] < 3:
            self._emit_error(
                tr("pair_fit: at least three atom pairs are needed to fix an orientation (got {shape})").format(shape=mobile.shape[0])
            )
            return

        try:
            rot, trans, rmsd = compute_kabsch(mobile, target)
        except ValueError as exc:
            self._emit_error(tr("pair_fit: {exc}").format(exc=exc))
            return

        # Those coordinates are the atom array's, in Angstrom, while
        # `apply_transform_to_object` takes its transform in scene units.
        try:
            viewer.apply_transform_to_object(
                rot.T,
                _scene_transform(viewer, mobile_object, rot.T, trans),
                object_id=mobile_object,
            )
        except Exception as exc:
            self._emit_error(tr("pair_fit: could not apply the transform: {exc}").format(exc=exc))
            return

        self._emit_message(
            tr("pair_fit: fitted on {shape} atom pairs (RMSD: {rmsd:.3f} Å)").format(shape=mobile.shape[0], rmsd=rmsd)
        )

    def _selection_coordinates(
        self, viewer, expression: str
    ) -> tuple[str, np.ndarray]:
        """Resolve a selection to ``(object_id, coordinates)`` in Angstrom, in order.

        Order matters here in a way it does not elsewhere: ``pair_fit`` matches
        atoms by position within the selection, so the coordinates come back in
        atom-array order rather than as an unordered set.

        Raises
        ------
        ValueError
            If the selection does not resolve, matches nothing, or the object
            carries no coordinates.
        """
        object_id, _, mask = self._resolve_selection_to_atom_mask(viewer, expression)
        entry = viewer.objects.get(object_id)
        atoms = getattr(getattr(entry, "state", None), "atoms", None)
        if atoms is None or "xyz" not in (atoms.dtype.names or ()):
            raise ValueError(f"'{expression}' is in an object with no coordinates")
        chosen = np.asarray(mask, dtype=bool)
        if not chosen.any():
            raise ValueError(f"'{expression}' matched no atoms")
        return object_id, np.asarray(atoms["xyz"], dtype=float)[chosen]

    @command("super")
    def super(
        self, mobile: str = "", target: str = "", cutoff: float = 2.0, cycles: int = 5
    ) -> None:
        """Superpose ``mobile`` onto ``target`` (sequence-independent variant)."""
        self._align_or_super(mobile, target, cutoff, cycles, cmd="super")

    @staticmethod
    def _residue_labels(viewer, object_id, indices):
        """``(numbers, chains, letters)`` for the selected residues of an object."""
        entry = viewer.objects.get(object_id)
        state = getattr(entry, "state", None)
        if state is None:
            return None
        rows = np.asarray(indices, dtype=int)

        def take(name):
            values = getattr(state, name, None)
            if values is None:
                return None
            values = np.asarray(values)
            if values.shape[0] <= (rows.max() if rows.size else -1):
                return None
            return values[rows]

        return take("residue_ids"), take("residue_chain_ids"), take("residue_oneletter")

    def _pair_residues(self, viewer, mob_obj, mob_indices, tgt_obj, tgt_indices):
        """Match residues between two selections, best rule first.

        Returns
        -------
        tuple or None
            ``(mobile_rows, target_rows, how)`` -- positions *within each
            selection* that correspond, and the name of the rule that paired
            them, for the report.

        Notes
        -----
        Three rules, in the order ChimeraX's ``match`` offers them:

        1. **chain and residue number.** Two models of the same molecule share
           numbering, and this is exact. It also spans a deletion correctly,
           because a residue absent from one model simply has no partner.
        2. **residue number alone**, for a single-chain comparison where the
           chains happen to be lettered differently.
        3. **sequence alignment** -- Needleman-Wunsch on the one-letter codes,
           which handles an insertion, a tag, or different numbering entirely.
           The aligner already existed in ``analysis/sequence.py`` and was
           called by nothing.

        Falling back to position is deliberately *not* one of the rules. That is
        what produced a silent wrong answer; refusing is better.
        """
        mob = self._residue_labels(viewer, mob_obj, mob_indices)
        tgt = self._residue_labels(viewer, tgt_obj, tgt_indices)
        if mob is None or tgt is None:
            return None
        mob_ids, mob_chains, mob_letters = mob
        tgt_ids, tgt_chains, tgt_letters = tgt

        def match_on(mob_keys, tgt_keys, how):
            if mob_keys is None or tgt_keys is None:
                return None
            lookup = {}
            for position, key in enumerate(tgt_keys):
                lookup.setdefault(key, position)   # first wins, as PyMOL does
            left, right = [], []
            for position, key in enumerate(mob_keys):
                found = lookup.get(key)
                if found is not None:
                    left.append(position)
                    right.append(found)
            if len(left) < 3:
                return None
            return np.asarray(left), np.asarray(right), how

        if mob_ids is not None and tgt_ids is not None:
            if mob_chains is not None and tgt_chains is not None:
                paired = match_on(
                    list(zip(map(str, mob_chains), map(str, mob_ids))),
                    list(zip(map(str, tgt_chains), map(str, tgt_ids))),
                    tr("chain and residue number"),
                )
                if paired is not None:
                    return paired
            paired = match_on(
                [str(x) for x in mob_ids], [str(x) for x in tgt_ids],
                tr("residue number"),
            )
            if paired is not None:
                return paired

        if mob_letters is None or tgt_letters is None:
            return None
        try:
            from ...analysis.sequence import needleman_wunsch  # noqa: PLC0415

            top, bottom, _score = needleman_wunsch(
                [str(x) for x in mob_letters],
                [str(x) for x in tgt_letters],
            )
        except Exception:  # noqa: BLE001 - an aligner that cannot run
            return None

        # Walk the two gapped rows together, counting real residues on each
        # side. A column with a residue on both sides is a pair; a column with
        # a gap advances only the other counter, which is precisely how an
        # insertion or a missing loop stops shifting everything after it.
        left, right, i, j = [], [], 0, 0
        for a, b in zip(top, bottom):
            has_a, has_b = a != "-", b != "-"
            if has_a and has_b:
                left.append(i)
                right.append(j)
            i += int(has_a)
            j += int(has_b)
        if len(left) < 3:
            return None
        return np.asarray(left), np.asarray(right), tr("sequence alignment")

    def _align_or_super(
        self,
        mobile_expr: str,
        target_expr: str,
        cutoff: float = 2.0,
        cycles: int = 5,
        *,
        cmd: str = "align",
    ) -> None:
        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return

        if not mobile_expr or not target_expr:
            self._emit_error(
                tr("Usage: {cmd} mobile_selection, target_selection [, cutoff [, cycles]]").format(cmd=cmd)
            )
            return

        try:
            cutoff = float(cutoff)
        except (TypeError, ValueError):
            cutoff = 2.0
        try:
            cycles = int(cycles)
        except (TypeError, ValueError):
            cycles = 5

        try:
            mob_obj, mob_name, mob_indices = self._resolve_selection_to_residue_indices(
                viewer, mobile_expr
            )
            tgt_obj, tgt_name, tgt_indices = self._resolve_selection_to_residue_indices(
                viewer, target_expr
            )
        except ValueError as exc:
            self._emit_error(str(exc))
            return

        # For super, we might want to match by name if indices differ?
        # For now, let's assume sequence-based matching (by index in the selection)
        # but only if number of residues is compatible.

        try:
            mob_coords = viewer.get_residue_positions(
                mob_indices if mob_indices else None, object_id=mob_obj
            )
            tgt_coords = viewer.get_residue_positions(
                tgt_indices if tgt_indices else None, object_id=tgt_obj
            )
        except Exception as exc:
            self._emit_error(tr("Failed to access coordinates for {cmd}: {exc}").format(cmd=cmd, exc=exc))
            return

        if mob_coords.size == 0 or tgt_coords.size == 0:
            self._emit_error(tr("Selections must contain at least one residue (CA)"))
            return

        count = min(mob_coords.shape[0], tgt_coords.shape[0])
        if count < 3:
            self._emit_error(tr("{cmd} requires at least three residues in each selection").format(cmd=cmd))
            return

        # `get_residue_positions` returns the renderer's coordinates, which are
        # Angstrom times ``_scale_factor``. Both the cutoff the user types and the
        # RMSD reported below are lengths in Angstrom, so the fit runs in Angstrom
        # and the translation is scaled back on the way out. Dividing both sets by
        # the same scalar leaves the Kabsch rotation untouched and scales its
        # translation exactly, so nothing else in the loop has to change.
        scale = viewer.scale_factor

        # Pair the residues by *identity*, not by position in the selection.
        #
        # This used to be `mob_coords[:count]` against `tgt_coords[:count]`,
        # with `count = min(len, len)` -- the longer selection simply truncated.
        # The comment above it said "for now, let's assume sequence-based
        # matching (by index in the selection)". Any two structures differing by
        # an insertion, a deletion, a missing loop or a different first residue
        # number were then superposed on mismatched residues, and the RMSD that
        # came back was meaningless **without saying so**, which is the worst
        # property a quantitative command can have.
        pairs = self._pair_residues(
            viewer, mob_obj, mob_indices, tgt_obj, tgt_indices
        )
        if pairs is None or len(pairs[0]) < 3:
            self._emit_error(
                tr("{cmd}: could not pair three residues between '{mobile_expr}' and '{target_expr}' -- they may be unrelated sequences").format(cmd=cmd, mobile_expr=mobile_expr, target_expr=target_expr)
            )
            return
        mob_rows, tgt_rows, how = pairs
        count = len(mob_rows)
        m_coords = mob_coords[mob_rows] / scale
        t_coords = tgt_coords[tgt_rows] / scale

        # Iterative outlier rejection
        current_mask = np.ones(count, dtype=bool)
        final_rmsd = 0.0
        final_rot = np.eye(3)
        final_trans = np.zeros(3)
        final_count = count

        for i in range(cycles + 1):
            subset_count = np.sum(current_mask)
            if subset_count < 3:
                break

            m_sub = m_coords[current_mask]
            t_sub = t_coords[current_mask]

            try:
                rot, trans, rmsd = compute_kabsch(m_sub, t_sub)
            except ValueError as exc:
                self._emit_error(tr("Fit failed on cycle {i}: {exc}").format(i=i, exc=exc))
                return

            final_rmsd = rmsd
            final_rot = rot
            final_trans = trans
            final_count = int(subset_count)

            if i < cycles:
                # Calculate all distances after this fit
                m_aligned = (m_coords @ rot) + trans
                dists = np.linalg.norm(m_aligned - t_coords, axis=1)
                new_mask = dists <= cutoff

                # If no change in mask, we converged
                if np.array_equal(new_mask, current_mask):
                    break

                # Ensure we have enough points left
                if np.sum(new_mask) < 3:
                    # Maybe too aggressive? Keep top 50%?
                    sorted_indices = np.argsort(dists)
                    new_mask = np.zeros(count, dtype=bool)
                    half = max(3, count // 2)
                    new_mask[sorted_indices[:half]] = True

                current_mask = new_mask
            else:
                break

        try:
            viewer.apply_transform_to_object(final_rot.T, final_trans * scale, object_id=mob_obj)
        except Exception as exc:
            self._emit_error(tr("Failed to apply {cmd} transform: {exc}").format(cmd=cmd, exc=exc))
            return

        self._emit_message(
            tr("{capitalize}: aligned {mob_name} onto {tgt_name} using {final_count}/{count} atoms (RMSD: {final_rmsd:.3f} Å)").format(capitalize=cmd.capitalize(), mob_name=mob_name, tgt_name=tgt_name, final_count=final_count, count=count, final_rmsd=final_rmsd)
        )

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    def _selection_requests_ca_only(self, expr: str) -> bool:
        text = (expr or "").strip()
        if not text:
            return False

        try:
            tokens = shlex_split(text)
        except Exception:
            return False

        found_ca = False
        other_named = False
        i = 0
        n = len(tokens)
        while i < n:
            tok = tokens[i].lower()
            if tok == "name" and i + 1 < n:
                name_tok = tokens[i + 1].strip().lower()
                if name_tok == "ca":
                    found_ca = True
                else:
                    other_named = True
                i += 2
                continue
            i += 1

        return found_ca and not other_named

    def _paired_atom_coords(
        self, viewer, mob_obj, mob_indices, mob_rows, tgt_obj, tgt_indices, tgt_rows
    ):
        """Atom coordinates for paired residues, matched by atom name.

        Returns
        -------
        tuple of numpy.ndarray, or None
            ``(mobile, target)`` of equal length, or ``None`` when the objects
            do not expose what is needed -- the caller then keeps its own
            behaviour rather than failing.
        """
        def atoms_of(object_id):
            entry = viewer.objects.get(object_id)
            state = getattr(entry, "state", None)
            atoms = getattr(state, "atoms", None)
            residue_ids = getattr(state, "residue_ids", None)
            all_res = getattr(state, "all_atom_res_ids", None)
            coords = getattr(state, "all_atom_coords", None)
            if atoms is None or residue_ids is None or all_res is None or coords is None:
                return None
            if "atom_name" not in (atoms.dtype.names or ()):
                return None
            return (
                np.asarray(coords, dtype=float),
                np.asarray(all_res),
                np.asarray(residue_ids),
                np.asarray(atoms["atom_name"], dtype=str),
            )

        left, right = atoms_of(mob_obj), atoms_of(tgt_obj)
        if left is None or right is None:
            return None
        mob_xyz, mob_res, mob_ids, mob_names = left
        tgt_xyz, tgt_res, tgt_ids, tgt_names = right

        mob_sel = np.asarray(mob_indices, dtype=int)
        tgt_sel = np.asarray(tgt_indices, dtype=int)
        if mob_sel.size == 0 or tgt_sel.size == 0:
            mob_sel = np.arange(mob_ids.shape[0])
            tgt_sel = np.arange(tgt_ids.shape[0])

        picked_mob, picked_tgt = [], []
        for m_row, t_row in zip(np.asarray(mob_rows), np.asarray(tgt_rows)):
            try:
                m_res = mob_ids[mob_sel[int(m_row)]]
                t_res = tgt_ids[tgt_sel[int(t_row)]]
            except (IndexError, ValueError):
                continue
            m_where = np.flatnonzero(mob_res == m_res)
            t_where = np.flatnonzero(tgt_res == t_res)
            if m_where.size == 0 or t_where.size == 0:
                continue
            lookup = {}
            for position in t_where:
                lookup.setdefault(str(tgt_names[position]).strip(), position)
            for position in m_where:
                partner = lookup.get(str(mob_names[position]).strip())
                if partner is not None:
                    picked_mob.append(position)
                    picked_tgt.append(partner)

        if len(picked_mob) < 1:
            return None
        return mob_xyz[np.asarray(picked_mob)], tgt_xyz[np.asarray(picked_tgt)]

    def _gather_atom_coords_for_residues(
        self,
        viewer,
        obj_id: str,
        obj_name: str,
        res_indices: list[int] | None,
    ) -> np.ndarray:
        """Return per-atom coordinates for the given residue indices."""
        try:
            entry = viewer.objects.get(obj_id)  # type: ignore[attr-defined]
        except Exception:
            entry = None
        if entry is None:
            raise ValueError(f"Unknown object in selection: {obj_name}")

        state = getattr(entry, "state", None)
        all_atom_coords = getattr(state, "all_atom_coords", None)
        all_atom_res_ids = getattr(state, "all_atom_res_ids", None)
        residue_ids = getattr(state, "residue_ids", None)

        if all_atom_coords is None or all_atom_res_ids is None or residue_ids is None:
            raise ValueError(
                f"Object {obj_name} does not expose atom-level coordinates for RMSD "
                "(try using '... and name ca' to fall back to CA-based RMSD)."
            )

        try:
            atom_coords_arr = np.asarray(all_atom_coords, dtype=float)
            atom_res_ids_arr = np.asarray(all_atom_res_ids)
            res_ids_arr = np.asarray(residue_ids)
        except Exception:
            raise ValueError(f"Could not access atom/residue ids for object {obj_name}")

        if atom_coords_arr.ndim != 2 or atom_coords_arr.shape[1] != 3:
            raise ValueError(f"Invalid atom coordinate array on object {obj_name}")

        # If no residue indices were given, use all atoms.
        if not res_indices:
            return atom_coords_arr.copy()

        keep_mask = np.zeros(atom_coords_arr.shape[0], dtype=bool)
        for ri in res_indices:
            if ri < 0 or ri >= res_ids_arr.shape[0]:
                continue
            rid = res_ids_arr[ri]
            try:
                keep_mask |= atom_res_ids_arr == rid
            except Exception:
                continue

        if not np.any(keep_mask):
            return np.zeros((0, 3), dtype=float)

        return atom_coords_arr[keep_mask].copy()

    # ------------------------------------------------------------------ #
    # ChimeraX's measurement suite
    #
    # PyMOL is the reference for the GUI and the UX; ChimeraX is the reference
    # for *functionality*, and this is the largest thing it has that ChiMOL had
    # nothing of -- eight `measure_*` commands against ChiMOL's distance, angle
    # and dihedral. These three are the ones computable from what ChiMOL already
    # holds; `measure_correlation` needs a map and is not built.
    # ------------------------------------------------------------------ #
    @command("measure_buriedarea", aliases=("buried_area",))
    def measure_buriedarea(
        self, sel1: Selection = "", sel2: Selection = "", probe: str = "",
    ) -> None:
        """Solvent-accessible area buried between two sets of atoms.

        The definition is that of ChimeraX's command: the buried area is
        the SAS area of each set alone, minus the area of the two together,
        **halved** -- because each set carries surface at the interface, so the
        interface area is half of what is buried in total.

        The two sets must be disjoint, and each set's own area is computed with
        *only that set present*: an atom in neither set does not occlude, which
        is what makes the number an interface area rather than a difference of
        two crowded surfaces.

        Parameters
        ----------
        sel1, sel2 : str
            The two atom sets. They must not overlap.
        probe : str, optional
            Probe radius in Angstrom; the ``solvent_radius`` setting by default.

        Notes
        -----
        Always the *solvent-accessible* surface, whatever ``dot_solvent`` says.
        A buried van der Waals area is not the quantity anyone means by "buried
        area", and silently answering a different question because a global flag
        happened to be off is the failure mode this file keeps finding.
        """
        from ...analysis.surface_area import atom_surface_areas
        from ...core.settings.registry import get_setting

        if not str(sel1).strip() or not str(sel2).strip():
            self._emit_error(
                tr("Usage: measure_buriedarea <selection 1>, <selection 2> [, probe]")
            )
            return

        window, viewer = self._require_window_and_viewer()
        if viewer is None:
            return
        try:
            id1, name1, mask1 = self._resolve_selection_to_atom_mask(viewer, str(sel1))
            id2, name2, mask2 = self._resolve_selection_to_atom_mask(viewer, str(sel2))
        except Exception as exc:
            self._emit_error(tr("measure_buriedarea: {exc}").format(exc=exc))
            return
        if id1 != id2:
            self._emit_error(
                tr("measure_buriedarea: both selections must be in one object ('{name1}' and '{name2}'); the area between two objects needs them merged with `create` first").format(name1=name1, name2=name2)
            )
            return

        mask1 = np.asarray(mask1, dtype=bool)
        mask2 = np.asarray(mask2, dtype=bool)
        overlap = int((mask1 & mask2).sum())
        if overlap:
            self._emit_error(
                tr("measure_buriedarea: the two selections share {overlap} atoms; they must be disjoint or the area is counted twice").format(overlap=overlap)
            )
            return
        if not mask1.any() or not mask2.any():
            self._emit_error(tr("measure_buriedarea: a selection matched no atoms"))
            return

        entry = viewer.objects.get(id1)
        atoms = getattr(getattr(entry, "state", None), "atoms", None)
        if atoms is None or "radius" not in (atoms.dtype.names or ()):
            self._emit_error(
                tr("measure_buriedarea: this structure carries no van der Waals radii")
            )
            return
        xyz = np.asarray(atoms["xyz"], dtype=float)
        radii = np.asarray(atoms["radius"], dtype=float)

        try:
            probe_radius = (
                float(str(probe).strip()) if str(probe).strip()
                else float(get_setting("solvent_radius"))
            )
        except ValueError:
            self._emit_error(tr("measure_buriedarea: probe must be a number, got {probe!r}").format(probe=probe))
            return
        density = int(get_setting("dot_density"))

        def sasa(mask: np.ndarray) -> float:
            """Total SAS area of a subset, with only that subset present."""
            return float(
                atom_surface_areas(
                    xyz[mask], radii[mask],
                    solvent_radius=probe_radius,
                    dot_solvent=True,
                    dot_density=density,
                ).sum()
            )

        area1 = sasa(mask1)
        area2 = sasa(mask2)
        both = sasa(mask1 | mask2)
        buried = 0.5 * (area1 + area2 - both)

        self._emit_message(
            tr("measure_buriedarea: {buried:.4g} A^2 buried between '{sel1}' and '{sel2}' (areas {area1:.4g} + {area2:.4g}, together {both:.4g}; probe {probe_radius:g} A)").format(buried=buried, sel1=sel1, sel2=sel2, area1=area1, area2=area2, both=both, probe_radius=probe_radius)
        )


    @command("measure_weight", aliases=("molecular_weight",), echo=False)
    def measure_weight(self, sel: Selection = "all") -> "float | None":
        """Molecular weight of a selection, in daltons (ChimeraX ``measure weight``).

        The masses are the IUPAC standard atomic weights, generated by
        ``analysis/make_elements.py``. Other viewers carry the same published
        weights, so a weight reported here and a weight reported there cannot
        differ by a rounding convention.
        """
        atoms, mask, _object_id = self._selection_atoms(sel, "measure_weight")
        if atoms is None:
            return
        chosen = np.asarray(mask, dtype=bool)
        count = int(chosen.sum())
        if not count:
            self._emit_error(tr("measure_weight: '{sel}' matched no atoms").format(sel=sel))
            return

        weights, unknown = self._atom_masses(atoms, chosen)
        if unknown == count:
            self._emit_error(
                tr("measure_weight: this structure carries no element symbols, so "
                "there is nothing to weigh")
            )
            return
        caveat = (tr(" ({count} of unknown element, not counted)").format(count=unknown)
                  if unknown else "")
        self._emit_message(
            tr("measure_weight: {count} atoms weigh {sum:.1f} Da{caveat}").format(count=count, sum=weights.sum(), caveat=caveat)
        )
        return float(weights.sum())

    @command("measure_center", aliases=("centroid",), echo=False)
    def measure_center(self, sel: Selection = "all") -> "list[float] | None":
        """Centre of a selection, in Angstrom (ChimeraX ``measure center``).

        Unweighted: the centre of the atoms, not the centre of mass. ChimeraX
        weights a *map* by density and atoms not at all, so this is the same
        quantity for the atom case, and saying "centre" rather than "centre of
        mass" is the honest name for it.
        """
        atoms, mask, _object_id = self._selection_atoms(sel, "measure_center")
        if atoms is None:
            return
        xyz = np.asarray(atoms["xyz"], dtype=float)[np.asarray(mask, dtype=bool)]
        if xyz.size == 0:
            self._emit_error(tr("measure_center: '{sel}' matched no atoms").format(sel=sel))
            return
        centre = xyz.mean(axis=0)
        self._emit_message(
            tr("measure_center: {n_xyz} atoms centred at [{centre:.3f}, {centre2:.3f}, {centre3:.3f}]").format(n_xyz=len(xyz), centre=centre[0], centre2=centre[1], centre3=centre[2])
        )
        return [float(v) for v in centre]

    @command("gyrate", aliases=("measure_rgyr", "radius_of_gyration"))
    def gyrate(self, sel: Selection = "all", mass_weighted: bool = True) -> float:
        """Radius of gyration of a selection (PyMOL ``gyrate``).

        The mass-weighted root-mean-square distance of the atoms from their
        centre of mass -- the single number that says how extended a structure
        is, and the one an experimentalist compares against a SAXS or FRET
        measurement.

        Parameters
        ----------
        sel : str, optional
            Which atoms. ``all`` by default.
        mass_weighted : bool, optional
            Weight by atomic mass, which is the definition that matches
            scattering. Pass ``off`` for the unweighted geometric value, which
            is what a coarse-grained model of equal beads wants.

        Returns
        -------
        float
            The radius in Angstrom, or ``0.0`` when nothing was selected.

        Notes
        -----
        Computed in **file units**, not scene units. The viewer holds
        coordinates scaled by ``_scale_factor``, and reading the radius straight
        off them gives an answer ten times too large -- which is exactly the bug
        this project has already had once, in the info panel.
        """
        atoms, mask, _object_id = self._selection_atoms(sel, "gyrate")
        if atoms is None:
            return 0.0
        chosen = np.asarray(mask, dtype=bool)
        xyz = np.asarray(atoms["xyz"], dtype=float)[chosen]
        if xyz.shape[0] < 2:
            self._emit_error(
                tr("gyrate: '{sel}' has {shape} atom(s); two are needed").format(sel=sel, shape=xyz.shape[0])
            )
            return 0.0

        if mass_weighted:
            weights, _unknown = self._atom_masses(atoms, chosen)
            weights = np.asarray(weights, dtype=float)
            if weights.sum() <= 0.0:
                weights = np.ones(xyz.shape[0], dtype=float)
        else:
            weights = np.ones(xyz.shape[0], dtype=float)

        total = float(weights.sum())
        centre = (weights[:, None] * xyz).sum(axis=0) / total
        offsets = xyz - centre
        squared = float((weights * np.einsum("ij,ij->i", offsets, offsets)).sum() / total)
        radius = float(np.sqrt(max(squared, 0.0)))

        # No scale division. `atoms["xyz"]` holds the file's own coordinates --
        # it is what `save` writes and what `distance` measures -- while the
        # *render* arrays are the scaled ones. Dividing here gave 1.64 A for a
        # lysozyme whose radius of gyration is 16.4, which is the same
        # factor-of-ten this project has already been bitten by from the other
        # direction, reading a radius off the scaled coordinates.
        kind = "mass-weighted" if mass_weighted else "geometric"
        self._emit_message(
            tr("gyrate: {radius:.3f} A over {shape} atoms ({kind})").format(radius=radius, shape=xyz.shape[0], kind=kind)
        )
        return radius

    @command("measure_inertia", aliases=("inertia",), echo=False)
    def measure_inertia(self, sel: Selection = "all") -> "dict | None":
        """Principal axes and moments of a selection (ChimeraX ``measure inertia``).

        The inertia tensor about the centre of mass, divided by the total mass
        (so the moments are in square Angstrom), and its eigenvectors: moments
        in ascending order, axes right-handed.

        **Mass-weighted** from the IUPAC element table.
        An element the table does not know contributes nothing and is *counted*:
        the message says how many, because a molecular weight quietly missing a
        metal is the kind of wrong number that gets published.
        """
        from ...analysis.elements import masses_for

        atoms, mask, _object_id = self._selection_atoms(sel, "measure_inertia")
        if atoms is None:
            return
        chosen = np.asarray(mask, dtype=bool)
        xyz = np.asarray(atoms["xyz"], dtype=float)[chosen]
        if xyz.shape[0] < 3:
            self._emit_error(
                tr("measure_inertia: '{sel}' has {shape} atoms; three are needed for a tensor").format(sel=sel, shape=xyz.shape[0])
            )
            return

        weights, unknown = self._atom_masses(atoms, chosen)
        total = float(weights.sum())
        if total <= 0.0:
            self._emit_error(
                tr("measure_inertia: no atom carried a recognised element, so the "
                "tensor would have no weight at all")
            )
            return

        # The tensor per unit mass, about the centre of mass:
        # I = <|r|^2> 1 - <r r^T>, both averages weighted by the masses.
        share = weights / total
        centre = share @ xyz
        centred = xyz - centre
        spread = np.einsum("i,ij,ik->jk", share, centred, centred)
        # eigh gives the moments in ascending order, one axis per column
        values, columns = np.linalg.eigh(np.trace(spread) * np.eye(3) - spread)
        axes = columns.T
        if np.linalg.det(axes) < 0:
            axes[2] *= -1.0  # a right-handed frame

        extents = [
            float(np.ptp(centred @ axis)) for axis in axes
        ]
        caveat = (tr("; {count} atoms of unknown element carried no weight").format(count=unknown)
                  if unknown else "")
        self._emit_message(
            tr("measure_inertia: mass-weighted ({total:.1f} Da){caveat}; centre of mass [{centre:.3f}, {centre2:.3f}, {centre3:.3f}], moments ").format(total=total, caveat=caveat, centre=centre[0], centre2=centre[1], centre3=centre[2])
            + ", ".join(f"{v:.4g}" for v in values)
            + tr("; extents along the axes ")
            + ", ".join(f"{e:.3g} A" for e in extents)
        )
        return {"mass": total, "center": centre.tolist(), "moments": values.tolist(),
                "axes": axes.tolist(), "extents": extents}
