"""Viewer: the labels methods (a mixin; see viewer.py)."""
from __future__ import annotations
from ._surface import Base



class LabelsMixin(Base):
    def set_labels(self, indices, texts, *, object_id: str | None = None) -> int:
        """Attach label text to atoms (PyMOL ``label``).

        Passing no indices clears every label, which is what
        ``cmd.label(sel, "")`` does.

        Parameters
        ----------
        indices : sequence of int
            Atom indices to label.
        texts : sequence of str
            Text per index; an empty string removes that atom's label.
        object_id : str, optional
            Object to label; defaults to the active one.

        Returns
        -------
        int
            Number of labels now attached to the object.
        """
        with self.activate_object(object_id):
            current = dict(self._labels or {})
            for index, text in zip(indices, texts):
                key = int(index)
                if text:
                    current[key] = str(text)
                else:
                    current.pop(key, None)
            self._labels = current
            self.update_view()
            return len(current)
    def clear_labels(self, *, object_id: str | None = None) -> None:
        """Remove every label from an object."""
        with self.activate_object(object_id):
            self._labels = {}
            self.update_view()
    def set_labels_visible(self, visible: bool) -> None:
        """Show or hide the label representation without discarding the text.

        The text lives in ``labels``; this is the representation's scope, so
        turning the labels back on puts back the atoms a `hide labels, sele`
        took away, and nothing that was written is lost either way.
        """
        self.set_representation_visible("labels", visible)
    @property
    def measurements(self) -> dict:
        """The named measurements, which the object list shows as rows.

        A property with a setter because this was a plain attribute that the
        *command layer* rebound from outside -- ``viewer._measurements = cur``
        in four places -- so nothing could notice a measurement appearing or
        going. That is the same defect the object registry was built to end,
        one list along: a measurement **is** an object in PyMOL's sense, with a
        name, a row and an on/off switch.

        Assigning bumps the object list's revision, because the panel draws
        both and a consumer should have one thing to watch, not two.
        """
        return self._measurements
    @measurements.setter
    def measurements(self, value: dict) -> None:
        self._measurements = dict(value or {})
        try:
            self.objects.touch("touch", "", "measurements",
                                label="measurements changed")
        except AttributeError:  # pragma: no cover - a viewer built from a dict
            pass

    def add_measurement(
        self, name: str, kind: str, positions, label: str = "", colour=None
    ) -> str:
        """Put one measurement in the store and return the name it got.

        The viewer owns the store, so the viewer writes it. This was a command
        group's private helper (`_add_measurement` on the measurements group),
        which meant every other feature that draws a measured thing -- the
        labelling plugin's inter-dye distances above all -- reached across the
        command layer into a sibling group for it. That reach is invisible
        until the sibling becomes a plugin, and then it is an `AttributeError`
        in a feature that has nothing to do with measuring.

        Parameters
        ----------
        name : str
            What to call it; empty picks ``<kind>_<n>``.
        kind : str
            ``distance``, ``angle``, ``dihedral`` -- what the positions mean.
        positions : numpy.ndarray
            The points, in render coordinates.
        label : str, optional
            What is drawn beside it.
        colour : sequence of float, optional
            RGBA; yellow by default, which is PyMOL's.

        Returns
        -------
        str
            The name it was stored under.
        """
        name = str(name or f"{kind}_{len(self.measurements)}")
        current = dict(self.measurements)
        current[name] = {
            "kind": kind,
            "positions": positions,
            "label": label,
            "color": list(colour) if colour is not None else [1.0, 1.0, 0.0, 1.0],
        }
        self.measurements = current
        self.update_view()
        return name
