"""Figure overlays: ``key``, ``scalebar``, ``label2d``, ``arrow2d``.

Each command edits the viewer's figure (plain data, :mod:`chimol.render.figure`)
and hands it back with ``set_figure``; the renderer draws it after the scene
and before the chrome, so a ``png`` carries it and the window's panels do not.
Positions are fractions of the image from its lower left, as ChimeraX's
``2dlabels`` and ``key`` take them.
"""
from __future__ import annotations

from chimol.i18n import tr

from ...render.figure import KEY_DEFAULTS, SCALEBAR_DEFAULTS
from ..base import BaseCmd
from ..registry import command

_OFF = ("off", "none", "delete", "clear", "false", "0")


def _float(text, default: float) -> float:
    text = str(text).strip()
    return float(text) if text else float(default)


class FigureMixin(BaseCmd):
    """The figure overlays of a picture: colour key, scale bar, 2-D labels and arrows."""

    def _figure_viewer(self):
        _window, viewer = self._require_window_and_viewer()
        # `set_figure` is on the declared face (core/api.py::ViewerAPI): a
        # viewer has it, so only its absence is asked about.
        if viewer is None:
            self._emit_error(tr("this viewer draws no figure overlays"))
            return None
        return viewer

    def _colour(self, spec: str, default=(1.0, 1.0, 1.0, 1.0)) -> tuple:
        spec = str(spec).strip()
        if not spec:
            return tuple(default)
        rgba = self._parse_color_spec(spec)
        return tuple(float(v) for v in list(rgba)[:4])

    @command("key", pymol=False)
    def key(self, spec: str = "", x: str = "", y: str = "", width: str = "",
            height: str = "", font: str = "", ticks: str = "", title: str = "") -> None:
        """Draw a colour key on the picture: ``key red:low white: blue:high``.

        ``key auto``           the palette and range of the last ``spectrum``
        ``key c1:l1 c2:l2 ..`` colours and their labels (a label may be empty)
        ``key ..., x=, y=``    lower-left corner, fractions of the picture
        ``key ..., width=, height=``  size, fractions of the picture
        ``key ..., ticks=on``  a tick from the bar to each label
        ``key ..., title=<text>``  a title over the bar (``title=off`` removes it)
        ``key off``            remove it

        Two or more colours with labels only at some of them draw a gradient;
        a label for every colour draws swatches.
        """
        viewer = self._figure_viewer()
        if viewer is None:
            return
        figure = viewer.figure
        text = str(spec).strip()
        if text.lower() in _OFF:
            figure["key"] = None
            viewer.set_figure(figure)
            self._emit_message(tr("key: removed"))
            return
        key = dict(figure.get("key") or {})
        if text.lower() == "auto":
            if not figure.get("spectrum"):
                self._emit_error(tr("key auto: colour something with spectrum first"))
                return
            key.update(auto=True, colors=None, labels=None)
        elif text:
            colours, labels = [], []
            for item in text.replace(",", " ").split():
                name, _sep, label = item.partition(":")
                try:
                    colours.append(self._colour(name))
                except ValueError as exc:
                    self._emit_error(tr("key: {exc}").format(exc=exc))
                    return
                labels.append(label)
            key.update(auto=False, colors=colours, labels=labels)
        elif not key:
            self._emit_error(tr("key: give colours (red:low white: blue:high) or auto"))
            return
        try:
            pos = key.get("pos", KEY_DEFAULTS["pos"])
            key["pos"] = (_float(x, pos[0]), _float(y, pos[1]))
            size = key.get("size", KEY_DEFAULTS["size"])
            key["size"] = (_float(width, size[0]), _float(height, size[1]))
            if str(font).strip():
                key["font"] = float(font)
            if str(ticks).strip():
                key["ticks"] = str(ticks).strip().lower() not in _OFF
            if str(title).strip():
                key["title"] = "" if str(title).strip().lower() in _OFF else str(title).strip()
        except ValueError as exc:
            self._emit_error(tr("key: {exc}").format(exc=exc))
            return
        figure["key"] = key
        viewer.set_figure(figure)
        self._emit_message(tr("key: shown"))

    @command("scalebar", pymol=False)
    def scalebar(self, length: str = "", units: str = "", x: str = "", y: str = "",
                 color: str = "", thickness: str = "", label: str = "") -> None:
        """Draw a scale bar measured at the centre of rotation: ``scalebar 20``.

        ``scalebar <length>[, A|nm]``  a bar that long (angstroms by default)
        ``scalebar ..., x=, y=``       its lower-left end, fractions of the picture
        ``scalebar ..., color=, thickness=, label=off``
        ``scalebar off``               remove it

        The bar follows the zoom: under perspective it is true at the depth of
        the centre of rotation, nearer and farther things are not.
        """
        viewer = self._figure_viewer()
        if viewer is None:
            return
        figure = viewer.figure
        text = str(length).strip()
        if text.lower() in _OFF:
            figure["scalebar"] = None
            viewer.set_figure(figure)
            self._emit_message(tr("scalebar: removed"))
            return
        bar = dict(figure.get("scalebar") or {})
        try:
            if text:
                bar["length"] = float(text)
            bar.setdefault("length", 10.0)
            if str(units).strip():
                unit = str(units).strip().lower()
                if unit not in ("a", "nm", "angstrom", "angstroms", "nanometer", "nanometers"):
                    raise ValueError(f"unknown unit {units!r} (A or nm)")
                bar["units"] = "nm" if unit.startswith("n") else "A"
            pos = bar.get("pos", SCALEBAR_DEFAULTS["pos"])
            bar["pos"] = (_float(x, pos[0]), _float(y, pos[1]))
            if str(color).strip():
                bar["color"] = self._colour(color)
            if str(thickness).strip():
                bar["thickness"] = float(thickness)
            if str(label).strip():
                bar["label"] = str(label).strip().lower() not in _OFF
        except ValueError as exc:
            self._emit_error(tr("scalebar: {exc}").format(exc=exc))
            return
        if bar["length"] <= 0:
            self._emit_error(tr("scalebar: the length must be positive"))
            return
        figure["scalebar"] = bar
        viewer.set_figure(figure)
        self._emit_message(tr("scalebar: {length:g} {units}").format(
            length=bar["length"], units="nm" if bar.get("units") == "nm" else "Å"))

    @command("label2d", pymol=False)
    def label2d(self, name: str = "", text: str = "", x: str = "", y: str = "",
                size: str = "", color: str = "", bg_color: str = "", margin: str = "",
                outline: str = "") -> None:
        """Put text on the picture: ``label2d title, Lysozyme, x=0.05, y=0.9``.

        ``label2d <name>, <text>[, x=, y=, size=, color=]``  add or change one
        ``label2d ..., bg_color=<color>, margin=<px>, outline=<px>``  a box behind
        it (``bg_color=off`` removes the box)
        ``label2d delete, <name>``  remove one; ``label2d off`` removes all

        ``x``/``y`` are the text's lower left, fractions of the picture.
        """
        viewer = self._figure_viewer()
        if viewer is None:
            return
        figure = viewer.figure
        labels = dict(figure.get("labels2d") or {})
        key = str(name).strip()
        if key.lower() == "off":
            figure["labels2d"] = {}
            viewer.set_figure(figure)
            self._emit_message(tr("label2d: removed all"))
            return
        if key.lower() == "delete":
            target = str(text).strip()
            if labels.pop(target, None) is None:
                self._emit_error(tr("label2d: no label named {name}").format(name=target))
                return
            figure["labels2d"] = labels
            viewer.set_figure(figure)
            return
        if not key:
            self._emit_error(tr("label2d: give a name and the text"))
            return
        entry = dict(labels.get(key) or {})
        try:
            if str(text).strip():
                entry["text"] = str(text).strip()
            entry.setdefault("text", key)
            entry["xpos"] = _float(x, entry.get("xpos", 0.05))
            entry["ypos"] = _float(y, entry.get("ypos", 0.9))
            if str(size).strip():
                entry["size"] = float(size)
            if str(color).strip():
                entry["color"] = self._colour(color)
            if str(bg_color).strip():
                entry["bg_color"] = (None if str(bg_color).strip().lower() in _OFF
                                     else self._colour(bg_color))
            if str(margin).strip():
                entry["margin"] = float(margin)
            if str(outline).strip():
                entry["outline"] = float(outline)
        except ValueError as exc:
            self._emit_error(tr("label2d: {exc}").format(exc=exc))
            return
        labels[key] = entry
        figure["labels2d"] = labels
        viewer.set_figure(figure)

    @command("arrow2d", pymol=False)
    def arrow2d(self, name: str = "", x0: str = "", y0: str = "", x1: str = "",
                y1: str = "", color: str = "", weight: str = "") -> None:
        """Draw an arrow on the picture: ``arrow2d a, 0.2, 0.2, 0.4, 0.5``.

        ``arrow2d <name>, x0, y0, x1, y1[, color=, weight=]``  from (x0, y0) to
        the head at (x1, y1), fractions of the picture from its lower left
        ``arrow2d delete, <name>``  remove one; ``arrow2d off`` removes all
        """
        viewer = self._figure_viewer()
        if viewer is None:
            return
        figure = viewer.figure
        arrows = dict(figure.get("arrows2d") or {})
        key = str(name).strip()
        if key.lower() == "off":
            figure["arrows2d"] = {}
            viewer.set_figure(figure)
            self._emit_message(tr("arrow2d: removed all"))
            return
        if key.lower() == "delete":
            target = str(x0).strip()
            if arrows.pop(target, None) is None:
                self._emit_error(tr("arrow2d: no arrow named {name}").format(name=target))
                return
            figure["arrows2d"] = arrows
            viewer.set_figure(figure)
            return
        if not key:
            self._emit_error(tr("arrow2d: give a name and the two ends"))
            return
        entry = dict(arrows.get(key) or {})
        try:
            start = entry.get("start", (0.3, 0.3))
            end = entry.get("end", (0.5, 0.5))
            entry["start"] = (_float(x0, start[0]), _float(y0, start[1]))
            entry["end"] = (_float(x1, end[0]), _float(y1, end[1]))
            if str(color).strip():
                entry["color"] = self._colour(color)
            if str(weight).strip():
                entry["weight"] = float(weight)
        except ValueError as exc:
            self._emit_error(tr("arrow2d: {exc}").format(exc=exc))
            return
        arrows[key] = entry
        figure["arrows2d"] = arrows
        viewer.set_figure(figure)
