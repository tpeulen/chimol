"""The measurement wizard's machine: pick atoms, get distances, angles, dihedrals.

The state (rows, prompt, menus) is :class:`chimol.ui.wizards.base.MeasurementWizard`;
this subclass is the runtime -- what the ``wizard`` command drives through
the polymorphic hooks (``start / action / finish / on_pick``). Moved here
from the command mixin, where it was an ``isinstance`` ladder over the
running wizard.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from chimol.i18n import mark, tr

from ..gui import WizardRow
from ..menus.objects import MenuEntry

import numpy as np

from .base import WIZARDS, Wizard
from ...geometry.measure import angle_between, dihedral_between

__all__ = ["MeasurementRunner", "atom_label"]


def atom_label(viewer, object_id: str, atom_index: int) -> str:
    """Name one atom the way a measurement's report should read."""
    entry = viewer.objects.get(object_id)
    obj_name = getattr(entry, "name", object_id)
    atoms = getattr(getattr(entry, "state", None), "atoms", None)
    if atoms is None or atom_index >= len(atoms):
        return f"{obj_name}/{atom_index}"
    names = atoms.dtype.names or ()
    parts = [str(obj_name)]
    if "chain" in names:
        chain = str(atoms["chain"][atom_index]).strip()
        if chain:
            parts.append(chain)
    resn = str(atoms["res_name"][atom_index]).strip() if "res_name" in names else ""
    resi = int(atoms["res_id"][atom_index]) if "res_id" in names else atom_index
    atom = str(atoms["atom_name"][atom_index]).strip() if "atom_name" in names else ""
    parts.append(f"{resn}{resi}" if resn else str(resi))
    if atom:
        parts.append(atom)
    return "/".join(parts)


#: PyMOL's measurement modes, and how many atoms each one waits for. The order
#: is PyMOL's own pop-up order, which is also increasing arity.
MEASUREMENT_MODES: tuple[tuple[str, str, int], ...] = (
    ("distance", mark("Distances"), 2),
    ("angle", mark("Angles"), 3),
    ("dihedral", mark("Dihedrals"), 4),
)

#: The fps.json distance types a distance between two **accessible volumes**
#: can be taken as (see the schema's ``distance_type``): the mean inter-dye
#: distance <R_DA>, its FRET-averaged <R_DA>_E, and the mean-position-to-
#: mean-position R_mp. An empty choice is the plain atom-to-atom distance.
DISTANCE_TYPES: tuple[tuple[str, str], ...] = (
    ("", mark("atoms")),
    ("RDAMean", "RDAMean <R_DA>"),
    ("RDAMeanE", "RDAMeanE <R_DA>_E"),
    ("Rmp", "Rmp R_mp"),
)

@dataclass
class MeasurementWizard(Wizard):
    """Click atoms; every two, three or four of them become a measurement.

    PyMOL's measurement wizard, and the reason it is a wizard rather than the
    ``distance`` command: naming two atoms in a selection expression means
    already knowing which two they are, and the whole point of measuring
    something on screen is that you do not.

    The state is deliberately small -- a mode and a list of picked atoms. Each
    completed group is handed straight to the measurement machinery and
    forgotten here, so the wizard owns nothing that would have to be rolled
    back; ``Delete`` works on the measurement objects, which are what the
    scene actually holds.

    Attributes
    ----------
    mode : str
        ``"distance"``, ``"angle"`` or ``"dihedral"`` -- see
        :data:`MEASUREMENT_MODES`.
    picks : list of tuple
        ``(object_id, atom_index, label)`` for each atom picked since the last
        completed measurement. Never longer than the mode's arity.
    created : list of str
        Names of the measurements this wizard has made, newest last, so
        ``Delete Last`` knows what to remove.
    """

    title = mark("Measurement")

    mode: str = "distance"
    picks: list = field(default_factory=list)
    created: list = field(default_factory=list)
    #: Which fps distance type a completed distance takes, when both picks
    #: landed on accessible volumes. Empty = the plain atom distance.
    distance_type: str = ""

    @property
    def wanted(self) -> int:
        """How many atoms the current mode needs."""
        for name, _label, count in MEASUREMENT_MODES:
            if name == self.mode:
                return count
        return 2

    @property
    def mode_label(self) -> str:
        """The current mode's name as the panel spells it."""
        for name, label, _count in MEASUREMENT_MODES:
            if name == self.mode:
                return label
        return self.mode.title()

    def panel(self) -> list[WizardRow]:
        """Return the banner, the mode pop-up, the picks so far, the buttons."""
        rows = [WizardRow("title", tr(self.title))]
        rows.append(WizardRow("menu", tr(self.mode_label), "mode"))
        if self.mode == "distance":
            label = next(
                (text for key, text in DISTANCE_TYPES if key == self.distance_type),
                "atoms",
            )
            rows.append(WizardRow("menu", tr("Type: {label}").format(label=tr(label)), "disttype"))
        # Buttons, not pop-up rows: the panel's vocabulary is PyMOL's three
        # kinds, and a `menu` row draws a drop-down arrow. A pick has no menu
        # behind it, so an arrow there is a control that does nothing -- and a
        # mis-clicked atom needs taking back anyway, which is what these do.
        for index, (_obj_id, _atom, label) in enumerate(self.picks):
            rows.append(WizardRow(
                "button", f"  {index + 1}. {label}   ×", "wizard unpick"
            ))
        if self.created:
            rows.append(WizardRow("button", tr("Delete Last"), "wizard delete, last"))
            rows.append(WizardRow("button", tr("Delete All"), "wizard delete, all"))
        rows.append(WizardRow("button", tr("Done"), "wizard done"))
        return rows

    def prompt(self) -> list[str]:
        """Return one line naming the atom being waited for."""
        prompts = {
            "distance": tr("Distance: pick atom {n} of {total}"),
            "angle": tr("Angle: pick atom {n} of {total}"),
            "dihedral": tr("Dihedral: pick atom {n} of {total}"),
        }
        template = prompts.get(self.mode, tr("Pick atom {n} of {total}"))
        return [template.format(n=len(self.picks) + 1, total=self.wanted)]

    def menu(self, tag: str):
        """Return the mode chooser, or the distance-type chooser."""
        if tag == "mode":
            return tuple(
                MenuEntry(tr(label), f"wizard mode, {name}")
                for name, label, _count in MEASUREMENT_MODES
            )
        if tag == "disttype":
            return tuple(
                MenuEntry(tr(text), f"wizard disttype, {key or 'atoms'}")
                for key, text in DISTANCE_TYPES
            )
        return ()

class MeasurementRunner(MeasurementWizard):
    """``wizard measurement``: the measurement wizard, running."""

    name = "measurement"
    aliases = ("measure",)
    #: Prefix for the measurement objects the wizard creates, so `Delete All`
    #: can tell its own from a `distance` typed at the prompt.
    MEASURE_OBJECT = "measure"
    #: Monte-Carlo pairs drawn for an AV-to-AV distance estimator. The clouds
    #: carry thousands of points; the estimators are means over independent
    #: draws, so ten thousand pairs land well inside the digit shown.
    _AV_DISTANCE_SAMPLES = 10_000
    # Scene-wide picks: measuring a FRET distance means clicking a dye's mean
    # bead in one object and an atom in another, and the ordinary pick searches
    # the active object only.
    scene_wide_picks = True

    def start(self, cmd, viewer, argument: str = "") -> None:
        viewer.wizard = self
        self.listen(cmd, viewer)
        self.refresh(cmd, viewer)
        cmd._emit_message(tr("wizard: measurement -- pick two atoms"))

    def action(self, cmd, viewer, name: str, argument: str = "") -> bool:
        if name == "mode":
            self.set_mode(cmd, viewer, argument)
        elif name == "disttype":
            self.set_distance_type(cmd, viewer, argument)
        elif name == "pick":
            self.pick(cmd, viewer, argument)
        elif name == "unpick":
            self.unpick(cmd, viewer)
        elif name == "delete":
            self.delete(cmd, viewer, argument)
        else:
            return False
        return True

    def finish(self, cmd, viewer, keep: bool = False) -> None:
        # Nothing to commit and nothing to undo: every completed measurement is
        # already a scene object, and PyMOL leaves them behind too. All that
        # ends is the picking.
        self.picks = []
        self.mark_picks(cmd, viewer)
        super().finish(cmd, viewer, keep)
        cmd._emit_message(tr("wizard: done"))

    def on_pick(self, cmd, viewer, atom_index) -> bool:
        self.pick(cmd, viewer, str(atom_index) if not isinstance(atom_index, str) else atom_index)
        return True

    def set_mode(self, cmd, viewer, argument: str) -> None:
        """Switch between distances, angles and dihedrals."""

        wanted = str(argument).strip().lower()
        names = [name for name, _label, _count in MEASUREMENT_MODES]
        if wanted not in names:
            cmd._emit_error(
                tr("wizard: unknown measurement mode {argument!r}; use one of {join}").format(argument=argument, join=', '.join(names))
            )
            return
        self.mode = wanted
        # Picks belong to the mode that was running: three atoms half-way to a
        # dihedral are not the start of a distance.
        self.picks = []
        self.refresh(cmd, viewer)
        cmd._emit_message(tr("wizard: measuring {mode}").format(mode=tr(self.mode_label).lower()))

    def atom_label(self, cmd, viewer, object_id: str, atom_index: int) -> str:
        return atom_label(viewer, object_id, atom_index)

    def set_distance_type(self, cmd, viewer, argument: str) -> None:
        """Choose what a completed distance means, when both ends are AVs."""

        # The menu spells the empty key "atoms" -- the command takes both.
        wanted = str(argument).strip() or ""
        if wanted == "atoms":
            wanted = ""
        names = [key for key, _text in DISTANCE_TYPES]
        if wanted not in names:
            cmd._emit_error(
                tr("wizard: unknown distance type {argument!r}; use one of {join}").format(argument=argument, join=', '.join(n or 'atoms' for n in names))
            )
            return
        self.distance_type = wanted
        self.refresh(cmd, viewer)
        label = next(
            (text for key, text in DISTANCE_TYPES if key == wanted), "atoms"
        )
        cmd._emit_message(tr("wizard: distances as {label}").format(label=tr(label)))

    def av_for_pick(self, cmd, viewer, object_id: str):
        """The accessible volume behind a picked object, or ``None``.

        A pick on a mean-position bead (``av_<position>_mp``) resolves the dye
        cloud through the back-link; a pick on any other object has no AV.
        """
        entry = viewer.objects.get(str(object_id))
        if entry is None:
            return None
        state = getattr(entry, "state", None)
        av = getattr(state, "av", None)
        if av is not None:
            return av
        linked = getattr(state, "mp_for_av", None)
        if linked:
            other = viewer.objects.get(str(linked))
            return getattr(getattr(other, "state", None), "av", None)
        return None

    def av_distance(self, av_one, av_two, distance_type: str) -> float | None:
        """One fps distance type between two accessible volumes, in Angstrom.

        ``Rmp`` is exact: the distance between the density-weighted means.
        ``RDAMean`` and ``RDAMeanE`` are means over the inter-dye distance
        distribution and are evaluated by Monte Carlo over independent draws
        from both clouds -- the estimators the fps schema defines, on the
        points the backends actually sampled, with a fixed seed so the same
        pair answers the same number.
        """
        one = np.asarray(av_one.points, dtype=float)
        two = np.asarray(av_two.points, dtype=float)
        if one.ndim != 2 or two.ndim != 2 or one.shape[0] < 2 or two.shape[0] < 2:
            return None
        if distance_type == "Rmp":
            m1 = np.asarray(av_one.mean_position, dtype=float).reshape(3)
            m2 = np.asarray(av_two.mean_position, dtype=float).reshape(3)
            return float(np.linalg.norm(m1 - m2))
        rng = np.random.default_rng(0)
        i = rng.integers(0, one.shape[0], self._AV_DISTANCE_SAMPLES)
        j = rng.integers(0, two.shape[0], self._AV_DISTANCE_SAMPLES)
        gap = np.linalg.norm(one[i, :3] - two[j, :3], axis=1)
        if distance_type == "RDAMean":
            return float(gap.mean())
        if distance_type == "RDAMeanE":
            # <R^-6>^(-1/6): the FRET-averaged distance. Guarded against a
            # vanishing draw, which a coarse grid can produce.
            gap = np.maximum(gap, 1e-6)
            return float((np.mean(gap ** -6.0)) ** (-1.0 / 6.0))
        return None

    def pick(self, cmd, viewer, argument: str) -> None:
        """Take one picked atom, and measure once the mode has enough of them."""
        text = str(argument).strip()
        if not text:
            return
        object_id = viewer.get_active_object_id()
        if ":" in text:
            object_id, _sep, text = text.partition(":")
        try:
            atom_index = int(text)
        except Exception:
            cmd._emit_error(tr("wizard: {argument!r} is not an atom index").format(argument=argument))
            return

        label = self.atom_label(cmd, viewer, object_id, atom_index)
        # PyMOL ignores a repeat of the atom just picked rather than measuring
        # an atom against itself, which is always zero and always a mis-click.
        if self.picks and self.picks[-1][:2] == (object_id, atom_index):
            return
        self.picks.append((object_id, atom_index, label))
        self.mark_picks(cmd, viewer)
        if len(self.picks) < self.wanted:
            self.refresh(cmd, viewer)
            return

        picks = list(self.picks)
        self.picks = []
        # The marks go with them: the group has become a measurement, which is
        # its own drawing, and leaving the pick markers behind would double it.
        self.mark_picks(cmd, viewer)
        self.commit(cmd, viewer, picks)
        self.refresh(cmd, viewer)

    def mark_picks(self, cmd, viewer) -> None:
        """Show the atoms picked so far with the selection marker.

        Clicking an atom and getting no acknowledgement until the *second*
        click is what makes a measurement feel like it missed -- and with
        nothing drawn there is no way to tell a mis-click from a mis-aim. The
        marker is the one the selection already uses, so a picked atom looks
        picked in the way everything else in the viewer does.
        """
        setter = getattr(viewer, "set_pick_markers", None)
        if not callable(setter):
            return
        try:
            setter([atom for _obj, atom, _label in self.picks])
        except Exception:
            pass

    def unpick(self, cmd, viewer) -> None:
        """Take back the last picked atom.

        Every pick row is this command, not one per index: the group is
        incomplete by definition -- a complete one has already become a
        measurement -- so there is only ever a short list, and dropping from
        the end is what a mis-click needs.
        """
        if not self.picks:
            cmd._emit_message(tr("measurement: no pick to take back"))
            return
        _obj, _atom, label = self.picks.pop()
        self.refresh(cmd, viewer)
        cmd._emit_message(tr("measurement: dropped {label}").format(label=label))

    def positions(self, cmd, viewer, picks) -> np.ndarray:
        """World coordinates for the picked atoms, in pick order.

        The **raw** `atoms["xyz"]`, not `all_atom_coords`: the latter is the
        scene array, centred and scaled by `_scale_factor`, and a measurement
        built from it reports ten times the Angstrom value and is drawn in the
        wrong place -- the renderer transforms what it is given into scene
        space itself.
        """
        out = np.empty((len(picks), 3), dtype=float)
        for row, (object_id, atom_index, _label) in enumerate(picks):
            entry = viewer.objects.get(object_id)
            atoms = getattr(getattr(entry, "state", None), "atoms", None)
            if atoms is None or atom_index >= len(atoms):
                raise ValueError(f"atom {atom_index} is not in {object_id}")
            out[row] = np.asarray(atoms["xyz"][atom_index], dtype=float).reshape(3)
        return out

    def commit(self, cmd, viewer, picks) -> None:
        """Turn a complete group of picks into a measurement on the scene."""
        try:
            points = self.positions(cmd, viewer, picks)
        except ValueError as exc:
            cmd._emit_error(tr("measurement: {exc}").format(exc=exc))
            return

        if self.mode == "distance" and self.distance_type:
            av_one = self.av_for_pick(cmd, viewer, picks[0][0])
            av_two = self.av_for_pick(cmd, viewer, picks[1][0])
            if av_one is None or av_two is None:
                cmd._emit_error(
                    tr("measurement: the chosen distance type needs two "
                    "accessible volumes -- pick dye mean beads "
                    "(av_*_mp objects)")
                )
                self.picks = []
                self.refresh(cmd, viewer)
                return
            value = self.av_distance(av_one, av_two, self.distance_type)
            digits = 2
        elif self.mode == "distance":
            value = float(np.linalg.norm(points[0] - points[1]))
            digits = 2
        elif self.mode == "angle":
            value = angle_between(points[0], points[1], points[2])
            digits = 1
        else:
            value = dihedral_between(*points[:4])
            digits = 1
        if value is None:
            cmd._emit_error(tr("measurement: degenerate geometry, nothing measured"))
            return
        text = f"{value:.{digits}f}"

        name = f"{self.MEASURE_OBJECT}_{len(self.created):02d}"
        if self.mode == "distance" and self.distance_type:
            text = f"{self.distance_type} {text}"
        cmd._add_measurement(viewer, name, self.mode, points, text)
        self.created.append(name)
        where = " - ".join(label for _o, _a, label in picks)
        unit = "A" if self.mode == "distance" else "deg"
        cmd._emit_message(f"{self.mode} {name}: {where} = {text} {unit}")

    def delete(self, cmd, viewer, which: str) -> None:
        """Remove the last measurement, or every one this wizard made."""
        wanted = str(which).strip().lower() or "last"
        if not self.created:
            cmd._emit_message(tr("measurement: nothing to delete"))
            return
        if wanted == "all":
            doomed = list(self.created)
            self.created = []
        else:
            doomed = [self.created.pop()]
        remaining = {
            key: value for key, value in viewer.measurements.items()
            if key not in set(doomed)
        }
        viewer.measurements = remaining
        viewer.update_view()
        self.refresh(cmd, viewer)
        cmd._emit_message(tr("measurement: deleted {n_doomed}").format(n_doomed=len(doomed)))


WIZARDS.register("measurement", MeasurementRunner, aliases=("measure",), owner="core")
