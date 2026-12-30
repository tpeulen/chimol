"""The labelling plan as a circle: chains round the rim, distances as chords.

An fps.json is a *network*. Its positions sit on chains at residue numbers and
its distances join them in pairs, and neither the JSON nor the editor's list of
rows shows the thing that matters about it -- which parts of the structure are
labelled, how the pairs cover them, and which pairs are long against their
Förster radius. That is a Circos plot: sequence round the rim, relationships
as chords across the middle.

One window, five tabs
---------------------
A labelling plan is one thing, so it is one panel: the **Network** as a circle,
the **Positions**, **Distances** and **FlexFit** as tables with a form under
each, and the document itself as **JSON**, under a header that loads, saves and
clears it. The tables and forms are declared (``views/fps_*.view.json``, drawn
by :mod:`emtk.view_form` -- see :mod:`.forms`), and every rule of the document
lives in :class:`~.editor.FpsEditor`, which the ``fps_*`` commands drive too:
a button here runs the command a script would type.

The drawing is :class:`~emtk.widgets.circle.CirclePlot`, ported from
pyCirclize (moshi4, MIT). The mapping from a document to that control:

======================  =====================================================
fps.json                the circle
======================  =====================================================
``chain_identifier``    a sector, sized to the residue span the chains cover
``residue_seq_number``  where a position sits along its sector
a position              a dot on the rim, labelled with its name
a distance              a chord between the two positions
``Forster_radius``      the chord's colour: FRET efficiency at the declared
                        distance, so a pair that is too long to measure reads
                        as cold and one near R0 as hot
======================  =====================================================

The colour is the point of the last row. A distance list says ``52.0`` and
``25.7`` in two columns; what an experimenter needs from it is *this pair is
measurable and that one is not*, which is a curve, not two numbers.
"""
from __future__ import annotations

import logging

from emtk import boxes, style
from emtk.painter import ALIGN_LEFT, ALIGN_RIGHT, ALIGN_VCENTER
from emtk.widgets.circle import CirclePlot
from emtk.widgets.combo import ComboBox
from emtk.widgets.tabs import TabBar
from chimol.i18n import mark, tr

from ...ui import palette, parts
from ...ui.gui import GuiWindow
from .editor import FpsEditor, editor_for


logger = logging.getLogger(__name__)

__all__ = ["FpsCirclePanel", "make_fps_circle_panel", "efficiency"]

_PAD = 8.0
_ROW = 14.0
#: Residues of padding either side of the labelled span of a chain, so a plan
#: whose positions are three residues apart still gets a readable sector.
_MARGIN = 8.0
#: Radii, in the control's 0..100 space: the rim band, the position dots, and
#: where the chords' feet land.
_RIM = (88.0, 96.0)
#: The dot sits *on* the rim band and its name outside it, past the residue
#: ticks -- three rings, so a position's name never lands on the scale that
#: says where it is.
_DOT_R = 92.0
_LABEL_R = 105.0
_FOOT_R = 84.0

#: The sector palette: one colour per chain, stable in the order the chains
#: appear so a plan looks the same each time it is drawn.
#: The dataset every document has: everything it declares.
ALL_DISTANCES = mark("All distances")

#: What a *selected* position, its partners and everything else are drawn in --
#: in the circle and on the structure, the same three colours in both, because
#: the whole point of the two pictures is that they are one thing seen twice.
#:
#: Magenta and cyan against grey: the pair a screening network is asked about
#: is "this position, and the ones it is measured against", and two colours
#: that cannot be confused with each other -- or with the greyed rest -- say
#: that faster than a label does.
SELECTED = (236, 72, 208, 255)
PARTNER = (72, 214, 232, 255)
MUTED = (140, 145, 155, 200)

#: What a hovered position and its distances are drawn in -- here, and in the
#: 3-D view, so the two read as the same act.
_HIGHLIGHT = (255, 214, 96, 255)
#: What the rest fade to while something is hovered. Dimming the others rather
#: than only brightening one is what makes a single chord findable in ninety-
#: nine of them.
_FADED = (120, 128, 145, 70)
#: The same highlight for the dye cloud, as the 0..1 RGBA the scene's colours
#: are written in.
_HIGHLIGHT_RGBA = (1.0, 0.84, 0.38, 0.85)
#: ...and for the distance lines, which are already yellow by default: a
#: highlight the same colour as the thing it highlights is not one.
_HIGHLIGHT_LINE = (0.25, 1.0, 0.92, 1.0)
#: How near the pointer has to be to a position's dot, in pixels.
_HOVER_REACH = 10.0

#: Chord widths: everything, a hovered position's, a selected position's. The
#: base is wider than a hairline on purpose -- a network of a hundred chords
#: drawn at one pixel is a smudge.
_CHORD_W = 2.2
_CHORD_HOVER_W = 3.0
_CHORD_SELECTED_W = 4.2

#: Dot radii, in the same three states.
_DOT_R_PLAIN = 3.5
_DOT_R_PARTNER = 5.0
_DOT_R_SELECTED = 7.0

#: And on the structure: how wide a distance line is drawn, and how the
#: mean-position bead is *scaled* when it belongs to the selection.
#:
#: A multiple of the size it already had, not a size: a bead's radius is in
#: scene units, which depend on the object's own scale -- writing 4.6 into an
#: object whose beads are 15 units across makes the highlighted marker smaller
#: than the ones it is supposed to stand out from.
_LINE_W = 3.0
_LINE_W_SELECTED = 7.0
_BEAD_MUTED = 0.8
_BEAD_PARTNER = 1.35
_BEAD_SELECTED = 1.9

#: How solid each role's dye cloud is. The muted ones nearly vanish: they are
#: still there (the network did not change), but a wireframe drawn at the same
#: strength as the two being asked about competes with them, and the question
#: was about two.
_CLOUD_ALPHA = {"selected": 0.75, "partner": 0.55, "muted": 0.12}

#: The tabs, in the order they are drawn.
#: Identities as well as captions: the bar shows them translated
#: (:meth:`FpsCirclePanel._current_tab` maps the selected tab back by position).
TABS: tuple[str, ...] = (mark("Network"), mark("Positions"), mark("Distances"), mark("FlexFit"), "JSON")

#: The header's buttons: ``(action, label, tooltip)``. Each runs a command
#: (or opens the dialog that ends in one), so a tour can wait for it.
HEADER: tuple = (
    ("load", mark("Load…"), mark("Open an fps.json labelling plan (dropping one on the viewer does the same).")),
    ("save", mark("Save"), mark("Write the plan back to its file.")),
    ("save_as", mark("Save as…"), mark("Write the plan to a new fps.json file.")),
    ("clear", mark("Clear"), mark("Remove every position, distance and dye cloud (asks first).")),
    ("guide", mark("Guide"), mark("A guided tour of the labelling plan editor.")),
    ("help", "?", mark("What each tab and button does.")),
)

#: What each tab is for, as its tooltip.
TAB_TIPS = {
    "Network": mark("The plan as a circle: positions on the rim, distances as chords."),
    "Positions": mark("Labelling positions: structure, attachment atom and dye of each."),
    "Distances": mark("Distances between two positions, and the scoring groups."),
    "FlexFit": mark("Flexible residues and bonds for the FlexFit simulation."),
    "JSON": mark("The fps.json text; edit it and press Apply."),
}

#: The fps.json filter of the file dialogs.
FPS_FILTER = mark("Labelling plan (*.fps.json *.json);;All files (*.*)")

_CHAIN_COLOURS = (
    (76, 114, 176), (85, 168, 104), (196, 78, 82), (129, 114, 179),
    (221, 132, 82), (100, 181, 205), (147, 120, 96), (218, 139, 195),
)


def efficiency(distance: float, forster_radius: float) -> float:
    """FRET efficiency at *distance* for a pair with this Förster radius.

    ``E = 1 / (1 + (R/R0)^6)`` -- the one number that says whether a declared
    distance is measurable by the pair that declares it.
    """
    if not (forster_radius > 0.0) or distance < 0.0:
        return 0.0
    return 1.0 / (1.0 + (float(distance) / float(forster_radius)) ** 6)


def _scene_colour(colour: tuple, alpha: float = 1.0) -> tuple:
    """A chrome colour (0..255) as the scene writes them (0..1).

    One definition, two spellings: the circle and the structure must show the
    same position in the same colour, and two hand-written palettes drift the
    first time one of them is adjusted.
    """
    return (colour[0] / 255.0, colour[1] / 255.0, colour[2] / 255.0, float(alpha))


def _heat(value: float) -> tuple:
    """Blue (low) through amber to red (high), for an efficiency in 0..1."""
    v = min(max(float(value), 0.0), 1.0)
    if v < 0.5:
        t = v / 0.5
        return (int(70 + 150 * t), int(120 + 80 * t), int(210 - 60 * t), 170)
    t = (v - 0.5) / 0.5
    return (int(220 + 20 * t), int(200 - 120 * t), int(150 - 110 * t), 190)


class FpsCirclePanel:
    """One fps.json document, drawn as a circular network.

    Parameters
    ----------
    viewer : Viewer
        Read for the scene's own plan when no file has been loaded.
    model : FpsModel, optional
        The document to draw. Without one the scene is read
        (:func:`~chimol.plugins.labelling.fps.model_from_scene`) each time the
        panel refreshes, so attaching a dye shows up here without a reload.
    """

    KEY = "fps_circle"

    def __init__(self, viewer, model=None, cmd=None) -> None:
        self.viewer = viewer
        self.cmd = cmd
        #: The document and its rules (shared with the commands through the command layer).
        self.editor = editor_for(cmd) if cmd is not None else FpsEditor(viewer=viewer)
        if model is not None:
            self.editor.adopt(model)
        self.source = "" if model is not None else "scene"
        self._gui = None
        #: Which set of distances is drawn -- a document can declare several
        #: (an fps.json's chi-squared sets are exactly that: the subsets each
        #: conformer model was scored against), and drawing all of them at once
        #: answers a question nobody asked.
        self.dataset = tr(ALL_DISTANCES)
        self.combo = ComboBox("", [tr(ALL_DISTANCES)])
        self._combo_box: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
        #: The position under the pointer, and where each one was drawn:
        #: ``name -> (x, y)`` in painter pixels, filled by the last draw. A
        #: hit test needs to know what was drawn where, and drawing is the only
        #: thing that knows.
        self.hovered: str | None = None
        #: The position clicked in the circle, if any. Hover is a glance;
        #: selection is a question -- "this one, and what is it measured
        #: against" -- and it holds until another is clicked.
        self.selected: str | None = None
        self._dots: dict[str, tuple[float, float]] = {}
        #: What the 3-D view looked like before a hover changed it, so leaving
        #: puts it back rather than leaving the scene permanently highlighted.
        self._restore: dict[str, object] = {}
        #: The tabs, and the state each one owns.
        self.tabs = TabBar(list(TABS))
        self._tab_box: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
        #: The editing tabs: one declared form each (``views/*.view.json``),
        #: built on first use.
        self._pages: dict = {}
        #: The JSON tab's editor, and the text it was filled from -- so a
        #: document changed elsewhere refills it and one being typed into does
        #: not get overwritten mid-keystroke.
        self._json = None
        self._json_text = ""
        self._json_box: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
        #: Whether a press landed in the editor, so the drag that follows
        #: belongs to it.
        self._dragging_json = False
        #: The page a press landed in, so its drag and release follow it.
        self._pressed_page = None
        #: A press just landed: the page learns whether it focused a field only
        #: in its next frame, so the keyboard is claimed until then.
        self._claim = False
        self._buttons: list[tuple] = []
        #: The open question (``ask``): ``(text, yes label, command, direct)``.
        self.pending = None
        #: The help page is showing instead of the tabs.
        self.show_help = False

    # -- the document ----------------------------------------------------- #
    @property
    def model(self):
        """The document drawn and edited: the editor's."""
        return self.editor.doc

    @model.setter
    def model(self, model) -> None:
        if model is None:
            self.editor.follow_scene = True
            self.editor.refresh()
        else:
            self.editor.adopt(model)

    @property
    def path(self) -> str:
        """Where the document came from: what Save writes back to."""
        return self.editor.path

    @path.setter
    def path(self, value: str) -> None:
        self.editor.path = str(value or "")

    # -- panel plumbing ------------------------------------------------- #
    @property
    def window_key(self) -> str:
        return self.KEY

    def attach(self, gui) -> None:
        self._gui = gui

    def window(self, **kwargs) -> GuiWindow:
        options = dict(key=self.KEY, title=mark("Labelling network"), x=90.0, y=110.0,
                       w=640.0, h=600.0, transient=False, resizable=True,
                       min_w=320.0, min_h=320.0)
        options.update(kwargs)
        return GuiWindow(body=self.draw, on_press=self.press,
                         on_drag=self.drag, on_release=self.release,
                         on_hover=self.hover, on_wheel=self.wheel,
                         on_double=self.double, on_key=self,
                         on_tooltip=self.tooltip, **options)

    def refresh(self) -> None:
        """Follow the scene (when the editor does), and take finished dye clouds in."""
        self.editor.refresh()
        self.editor.poll()

    def animating(self) -> bool:
        """Frames while accessible volumes are being computed, or a form asks for one."""
        return self.editor.busy or any(page.wants_frame for page in self._pages.values())

    def run(self, line: str, direct) -> None:
        """Run *line* as a command (so history and tours see it), else call *direct*."""
        if self.cmd is not None:
            self.cmd.do(line)
        else:
            direct()
        self._json_text = ""
        self._bump()

    # -- datasets -------------------------------------------------------- #
    def datasets(self) -> list:
        """The distance sets this document offers, as ``(label, keys)``.

        Everything it declares, then each named set -- an fps.json's
        ``chi2_*`` sections list the distances one conformer model was scored
        against, which is what "several datasets" means in this format.
        """
        out = [(tr(ALL_DISTANCES), None)]
        for name, body in (self.model.score_sets if self.model else {}).items():
            keys = body.get("distances") if isinstance(body, dict) else None
            if keys:
                out.append((f"{name} ({len(keys)})", [str(k) for k in keys]))
        return out

    def distances(self) -> dict:
        """The distances the chosen dataset draws."""
        declared = (self.model.distances if self.model else {}) or {}
        for label, keys in self.datasets():
            if label == self.dataset and keys is not None:
                return {k: declared[k] for k in keys if k in declared}
        return declared

    def choose(self, dataset: str) -> bool:
        """Draw *dataset* -- by label, or by the name it has in the document.

        The chooser is filled first. Its options are built from the document
        and the document may have arrived since the last draw, so setting an
        index into a stale list picks nothing and the next draw resets it --
        which read as "the command took the argument and ignored it".
        """
        self._sync_combo()
        for index, (label, _keys) in enumerate(self.datasets()):
            if dataset in (label, label.partition(" (")[0]):
                self.dataset = label
                self.combo.index = index
                self._apply_dataset()
                self._bump()
                return True
        return False

    def _apply_dataset(self) -> None:
        """Show the chosen distances in the 3-D view as well as in the circle.

        One choice, both pictures. The lines between dye clouds are the same
        ninety-nine distances the chords are, and ninety-nine of them at once
        is a hairball whichever way it is drawn -- so choosing the set a
        conformer model was scored against hides the rest here too.

        Only the document's own distances are governed: a line drawn by hand
        between two atoms is not part of any dataset and stays as it is.
        """
        viewer = self.viewer
        declared = (self.model.distances if self.model else {}) or {}
        if viewer is None or not declared:
            return
        wanted = set(self.distances())
        current = dict(getattr(viewer, "measurements", None) or {})
        changed = False
        for name, fields in current.items():
            if name not in declared or not isinstance(fields, dict):
                continue
            visible = name in wanted
            if bool(fields.get("visible", True)) != visible:
                current[name] = dict(fields, visible=visible)
                changed = True
        if changed:
            viewer.measurements = current
            viewer.update_view()

    def _sync_combo(self) -> None:
        """Keep the chooser's options and its value on the document."""
        labels = [label for label, _keys in self.datasets()]
        if labels != self.combo.options:
            # Keep the current choice across a refill when the document still
            # offers it -- a redraw is not a reason to go back to "everything".
            keep = self.dataset if self.dataset in labels else labels[0]
            self.combo.set_options(labels, labels.index(keep))
            self.dataset = keep
        elif self.combo.value != self.dataset:
            self.dataset = self.combo.value

    # -- the mapping ---------------------------------------------------- #
    def chains(self) -> dict:
        """``chain -> (first residue, last residue)`` over the plan's positions.

        The sector for a chain spans the residues it actually labels, padded --
        not the whole chain. A plan labels a handful of sites, and a sector
        sized to a 164-residue chain puts them within two degrees of each
        other; sized to what is labelled, the plot is about the plan.
        """
        spans: dict[str, list[float]] = {}
        for fields in (self.model.positions if self.model else {}).values():
            chain = str(fields.get("chain_identifier", "") or "?")
            try:
                residue = float(fields.get("residue_seq_number", 0) or 0)
            except (TypeError, ValueError):
                continue
            low, high = spans.get(chain, [residue, residue])
            spans[chain] = [min(low, residue), max(high, residue)]
        return {
            chain: (low - _MARGIN, high + _MARGIN)
            for chain, (low, high) in spans.items()
        }

    def build(self, x: float, y: float, w: float, h: float) -> CirclePlot:
        """The plot for this document, in the given box.

        Separate from :meth:`draw` so a test can ask what a document *becomes*
        without a painter -- which sectors, which dots, which chords -- rather
        than counting triangles.
        """
        circle = CirclePlot(x, y, w, h, space=4.0)
        spans = self.chains()
        for index, (chain, span) in enumerate(sorted(spans.items())):
            circle.sector(chain, span,
                          colour=_CHAIN_COLOURS[index % len(_CHAIN_COLOURS)])

        # A tick every ten residues, labelled at the ends: without a scale the
        # rim is a decoration, and "which end of the chain is this" is the
        # first thing anyone asks of a circular layout.
        for chain, (low, high) in sorted(spans.items()):
            step = max(10.0, round((high - low) / 6.0 / 10.0) * 10.0)
            marks = []
            value = float(int((low + step) // step) * step)
            while value < high:
                marks.append(value)
                value += step
            # A tick that lands where a position does is dropped: both label
            # outward at the same angle, so the scale writes over the name of
            # the thing the scale is there to locate.
            sites = [r for c, r in self._sites() if c == chain]
            clear = max(step * 0.35, 3.0)
            marks = [m for m in marks if all(abs(m - site) > clear for site in sites)]
            circle.ticks(chain, marks, _RIM[1],
                         labels=[str(int(m)) for m in marks], length=2.5,
                         colour=style.DIM)

        self._dots = {}
        partners = self.partners(self.selected) if self.selected else set()
        for name, fields in (self.model.positions if self.model else {}).items():
            chain = str(fields.get("chain_identifier", "") or "?")
            if chain not in spans:
                continue
            try:
                residue = float(fields.get("residue_seq_number", 0) or 0)
            except (TypeError, ValueError):
                continue
            colour, radius = self._dot_style(name, partners, fields)
            circle.point(chain, residue, _DOT_R, radius=radius, colour=colour)
            circle.text(chain, residue, _LABEL_R, str(name),
                        colour=palette.readable(colour, style.WINDOW_BG)
                        if (self.selected or self.hovered == name) else style.TEXT)
            # Where it landed, for the hit test. Asked of the plot rather than
            # recomputed, so the dot the pointer finds is the dot that was
            # drawn even when the layout changes.
            sector = circle.get_sector(chain)
            if sector is not None:
                self._dots[name] = circle.to_pixels(sector.x_to_rad(residue), _DOT_R)

        for fields in self.distances().values():
            first = str(fields.get("position1_name", ""))
            second = str(fields.get("position2_name", ""))
            one, two = self._site(first), self._site(second)
            if one is None or two is None:
                continue
            declared = fields.get("distance")
            r0 = fields.get("Forster_radius")
            colour = style.with_alpha(style.DIM, 130)
            if isinstance(declared, (int, float)) and isinstance(r0, (int, float)):
                colour = _heat(efficiency(float(declared), float(r0)))
            colour, width = self._chord_style(first, second, colour)
            circle.link((one[0], one[1], one[1]), (two[0], two[1], two[1]),
                        r=_FOOT_R, colour=colour, width=width)
        return circle

    def partners(self, position_name: str) -> set:
        """The positions *position_name* is measured against, in this dataset.

        The dataset, not the whole document: what is drawn is what is being
        asked about, and a partner in a set that is not on screen is not one
        the picture can show.
        """
        out = set()
        for fields in self.distances().values():
            one = str(fields.get("position1_name", ""))
            two = str(fields.get("position2_name", ""))
            if position_name == one:
                out.add(two)
            elif position_name == two:
                out.add(one)
        return out

    def select(self, position_name) -> bool:
        """Select a position (``None`` clears it). Returns whether it moved."""
        wanted = str(position_name) if position_name else None
        if wanted == self.selected:
            return False
        self.selected = wanted
        self._show_selection()
        self._bump()
        return True

    def _dot_style(self, name: str, partners: set, fields: dict) -> tuple:
        """How one position's dot is drawn: the colour, and how big.

        With a selection, the three colours mean what they mean on the
        structure as well -- this one, the ones it is measured against, and the
        rest. With none, a position keeps its own colour and a hover lifts it.
        """
        if self.selected is not None:
            if name == self.selected:
                return SELECTED, _DOT_R_SELECTED
            if name in partners:
                return PARTNER, _DOT_R_PARTNER
            return MUTED, _DOT_R_PLAIN
        if self.hovered == name:
            return _HIGHLIGHT, _DOT_R_PARTNER
        return _position_colour(fields), _DOT_R_PLAIN

    def _chord_style(self, first: str, second: str, colour: tuple) -> tuple:
        """How one distance's chord is drawn -- colour and width."""
        if self.selected is not None:
            if self.selected in (first, second):
                return SELECTED, _CHORD_SELECTED_W
            return MUTED, _CHORD_W * 0.7
        if self.hovered is not None:
            if self.hovered in (first, second):
                return _HIGHLIGHT, _CHORD_HOVER_W
            return _FADED, _CHORD_W * 0.7
        return colour, _CHORD_W

    def _sites(self) -> list:
        """``(chain, residue)`` for every position that has both."""
        out = []
        for name in (self.model.positions if self.model else {}):
            site = self._site(name)
            if site is not None:
                out.append(site)
        return out

    def _site(self, position_name: str):
        """``(chain, residue)`` of a named position, or ``None``."""
        fields = (self.model.positions if self.model else {}).get(position_name)
        if not isinstance(fields, dict):
            return None
        try:
            return (str(fields.get("chain_identifier", "") or "?"),
                    float(fields.get("residue_seq_number", 0) or 0))
        except (TypeError, ValueError):
            return None

    # -- drawing --------------------------------------------------------- #
    def draw(self, p, rect) -> None:
        """The header, the tab strip, whichever tab is open, and the status line."""
        self.refresh()
        self._buttons = []
        self._claim = False
        y = rect.y + 2.0
        self._draw_header(p, rect.x + _PAD, y, rect.w - 2 * _PAD)
        y += _ROW + 6.0
        if self.pending is not None:
            y = self._draw_question(p, rect.x + _PAD, y, rect.w - 2 * _PAD)
        status_h = _ROW + 2.0
        bottom = rect.y + rect.h - status_h
        if self.show_help:
            body = _Box(rect.x, y, rect.w, max(bottom - y, 1.0))
            self._tab_box = (0.0, 0.0, 0.0, 0.0)
            self._page("Help").draw(p, body.x + _PAD, body.y, body.w - 2 * _PAD, body.h)
        else:
            self._tab_box = (rect.x + _PAD, y, rect.w - 2 * _PAD, _ROW + 6.0)
            for item, source in zip(self.tabs.items, TABS):
                item.label = tr(source)
            self.tabs.draw(p, *self._tab_box)
            body_y = self._tab_box[1] + self._tab_box[3] + 4.0
            body = _Box(rect.x, body_y, rect.w, max(bottom - body_y, 1.0))
            current = self._current_tab()
            if current == "Network":
                self._draw_network(p, body)
            elif current == "JSON":
                self._draw_json(p, body)
            else:
                self._page(current).draw(p, body.x + _PAD, body.y, body.w - 2 * _PAD, body.h)
        message = self.editor.status
        if self.editor.busy:
            message = self.editor.av_message or tr("Computing accessible volumes…")
        p.text(rect.x + _PAD, bottom, rect.w - 2 * _PAD, status_h, ALIGN_VCENTER | ALIGN_LEFT,
               message or (self.path or tr("not saved to a file yet")),
               style.TEXT_DANGER if self.editor.status_error and not self.editor.busy
               else style.DIM)

    def _draw_header(self, p, x: float, y: float, w: float) -> None:
        """Load, Save, Save as, Clear, Guide and ? -- the document's own buttons."""
        right = x + w
        for action, label, _tip in HEADER:
            shown = tr(label)
            bw = max(p.text_width(shown) + 14.0, 24.0)
            if x + bw > right:
                break
            self._button(p, x, y, bw, shown, action,
                         active=(action == "help" and self.show_help))
            x += bw + 4.0

    def _draw_question(self, p, x: float, y: float, w: float) -> float:
        """The open question, with its two answers; returns where the body starts."""
        text, yes, _line, _direct = self.pending
        boxes.frame(p, x, y, w, _ROW + 8.0, style.TEXT_WARNING, style.FRAME_BG)
        yes_w = max(p.text_width(yes) + 14.0, 50.0)
        no = tr("Keep")
        no_w = max(p.text_width(no) + 14.0, 50.0)
        p.text(x + 4.0, y, w - yes_w - no_w - 16.0, _ROW + 8.0, ALIGN_VCENTER | ALIGN_LEFT,
               text, style.TEXT)
        self._button(p, x + w - yes_w - no_w - 6.0, y + 3.0, yes_w, yes, "answer_yes")
        self._button(p, x + w - no_w - 2.0, y + 3.0, no_w, no, "answer_no")
        return y + _ROW + 12.0

    def _page(self, which: str):
        """The declared form of one editing tab (or the help page)."""
        page = self._pages.get(which)
        if page is None:
            from .forms import (  # noqa: PLC0415
                DistancesView,
                FlexFitView,
                FormPage,
                PositionsView,
                load_spec,
                positions_spec,
            )

            if which == "Positions":
                page = FormPage(positions_spec(), PositionsView(self))
            elif which == "Distances":
                page = FormPage(load_spec("fps_distances.view.json"), DistancesView(self))
            elif which == "FlexFit":
                page = FormPage(load_spec("fps_flexfit.view.json"), FlexFitView(self))
            else:
                page = FormPage(load_spec("fps_help.view.json"), object())
            self._pages[which] = page
        return page

    def _draw_json(self, p, rect) -> None:
        """The document itself, as text; Apply reads it back."""
        editor = self._json_editor()
        buttons_h = _ROW + 6.0
        self._json_box = (rect.x + _PAD, rect.y, rect.w - 2 * _PAD,
                          max(rect.h - buttons_h - _PAD, 40.0))
        editor.draw(p, *self._json_box)
        y = rect.y + rect.h - buttons_h
        self._button(p, rect.x + rect.w - _PAD - 70.0, y, 70.0, tr("Apply"), "apply_json")

    def _button(self, p, x: float, y: float, w: float, label: str, action: str,
                active: bool = False) -> None:
        """One button; the press handler looks it up by the box it drew."""
        parts.button(p, x, y, w, _ROW + 2.0, label, on=active)
        self._buttons.append((x, y, w, _ROW + 2.0, action))

    def control_rect(self, name: str):
        """Where control *name* was drawn last frame, ``(x, y, w, h)``, or ``None``.

        The vocabulary a guided tour points at: a header button by its action
        (``load``, ``save``, ``clear``, ``guide``), a tab by ``tab_<Name>``, and
        anything a form drew by its action or attribute (``add_row``,
        ``compute``, ``pos_rows``...).
        """
        for x, y, w, h, action in self._buttons:
            if action == name:
                return (x, y, w, h)
        if name.startswith("tab_") and self._tab_box[2] > 0.0:
            wanted = name[4:]
            if wanted in TABS:
                index = TABS.index(wanted)
                item = self.tabs.items[index]
                for one, item_x, item_w in getattr(self.tabs, "_geometry", None) or ():
                    if one is item:
                        return (item_x, self._tab_box[1], item_w, self._tab_box[3])
                x, y, w, h = self._tab_box
                share = w / len(TABS)
                return (x + share * index, y, share, h)
        current = "Help" if self.show_help else self._current_tab()
        page = self._pages.get(current)
        if page is not None and name in page.rects:
            return tuple(page.rects[name])
        return None

    def _draw_network(self, p, rect) -> None:
        self.refresh()
        positions = (self.model.positions if self.model else {}) or {}
        if not positions:
            p.text(rect.x + _PAD, rect.y + _PAD, rect.w - 2 * _PAD, _ROW,
                   ALIGN_VCENTER | ALIGN_LEFT,
                   tr("No labelling positions. `add_dye` or `fps_load` first."), style.DIM)
            return

        self._sync_combo()
        header = rect.y + _PAD
        drawn = self.distances()
        p.text(rect.x + _PAD, header, rect.w - 2 * _PAD, _ROW,
               ALIGN_VCENTER | ALIGN_LEFT,
               tr("{n_positions} positions, {n_drawn} distances").format(n_positions=len(positions), n_drawn=len(drawn))
               + (f" -- {self.hovered}" if self.hovered else ""),
               style.GOLD if self.hovered else style.DIM)

        # The chooser, only where there is something to choose: a document with
        # one set of distances does not need a control that can only say so.
        top = header + _ROW + 2.0
        if len(self.datasets()) > 1:
            self._combo_box = (rect.x + _PAD, top, min(rect.w - 2 * _PAD, 200.0), _ROW + 4.0)
            self.combo.draw(p, *self._combo_box)
            top += _ROW + 8.0
        else:
            self._combo_box = (0.0, 0.0, 0.0, 0.0)

        # Square, and inset by the widest label the rim carries: the labels are
        # drawn outside the ring, so a circle fitted to the box writes them off
        # the edge of the window.
        inset = max(24.0, min(rect.w, rect.h) * 0.16)
        side = max(60.0, min(rect.w - 2 * inset, rect.h - (top - rect.y) - inset - _ROW))
        box = (rect.x + (rect.w - side) * 0.5,
               top + (rect.h - (top - rect.y) - side - _ROW) * 0.5, side, side)
        self.build(*box).draw(p)
        self._legend(p, rect)
        # Drawn last: an open popup belongs over everything the panel drew.
        if self.combo.open and self._combo_box[2] > 0.0:
            self.combo.draw(p, *self._combo_box)

    # -- the editing tabs -------------------------------------------------- #
    def _json_editor(self):
        """The document as text, in the chrome's own editor."""
        if self._json is None:
            from emtk.widgets import text_editor as te  # noqa: PLC0415

            # The same editor `fps_edit` opens, with the same JSON colouring:
            # one editor, in the window that shows what the text means.
            language = None
            for name, one in te.shipped_languages().items():
                if name.lower() == "json":
                    language = one
                    break
            self._json = te.TextEditor("", language)
            self._json_text = ""
        if self._json_text != self.editor.json_text or not self._json_text:
            self._json_text = self.editor.json_text
            self._json.set_text(self._json_text)
        return self._json

    def apply_json(self) -> bool:
        """Read the JSON tab back into the document. Returns whether it parsed."""
        if self._json is None:
            return False
        text = self._json.text
        ok = self.editor.apply_json_text(text)
        if ok:
            self.source = self.source if self.source not in ("", "scene") else "edited"
            self._json_text = ""
        self._say(self.editor.status)
        self._bump()
        return ok

    def save(self) -> bool:
        """Write the document back to the file it came from."""
        if self._current_tab() == "JSON" and self._json is not None \
                and self._json.text != self._json_text:
            self.apply_json()
        if not self.path:
            self.editor.say(tr("fps_circle: no file to save to -- `fps_save <path>` first"), True)
            self._say(self.editor.status)
            return False
        ok = self.editor.save(self.path)
        self._say(self.editor.status)
        return ok

    def add_record(self, which: str) -> str:
        """Add a position or a distance row (what Add Row does on that tab)."""
        if which == "Positions":
            name = self.editor.add_position_row()
        else:
            name = self.editor.add_distance_row()
        self._bump()
        return name

    def remove_record(self, which: str) -> str:
        """Remove the selected position (with its distances) or distance."""
        if which == "Positions":
            name = self.editor.selected_pos
            if name:
                self.editor.delete_positions([name])
        else:
            name = self.editor.selected_dist
            if name:
                self.editor.delete_distances([name])
        self._bump()
        return name

    def ask(self, text: str, yes: str, line: str, direct) -> None:
        """Ask before doing something that cannot be undone: *line* runs on Yes."""
        self.pending = (str(text), str(yes), str(line), direct)
        self._bump()

    def answer(self, yes: bool) -> None:
        """Answer the open question."""
        pending, self.pending = self.pending, None
        if pending is not None and yes:
            self.run(pending[2], pending[3])
        self._bump()

    def choose_file(self, title: str, mode: str, file_type: str, on_choose) -> None:
        """Ask for a path in the chrome's file dialog; *on_choose(path)* when one is chosen."""
        gui = self._gui
        if gui is None:
            self.editor.say(tr("No file dialog here: use the command."), True)
            return
        from ...ui.dialogs.file_dialog import open_file_dialog  # noqa: PLC0415

        start = str(self.path and __import__("pathlib").Path(self.path).parent or "") or None
        open_file_dialog(gui, mode=mode, title=title, file_type=file_type,
                         start_dir=start, on_choose=on_choose)

    def _current_tab(self) -> str:
        """The selected tab's source name (``TABS``), whatever language it is shown in.

        By position, not by caption: the bar's captions are translated as they
        are painted, so a caption is never an identity.
        """
        selected = self.tabs.selected
        if selected is None:
            return TABS[0]
        try:
            return TABS[self.tabs.items.index(selected)]
        except (ValueError, IndexError):
            return selected.label

    def open_tab(self, name: str) -> bool:
        """Show tab *name* (``Network``, ``Positions``...); returns whether it exists."""
        for index, source in enumerate(TABS):
            if source.lower() == str(name).strip().lower():
                self.tabs.select(index)
                self.show_help = False
                self._bump()
                return True
        return False

    def _say(self, message: str) -> None:
        """Put a line where the user is looking: the chrome's status line."""
        gui = self._gui
        if gui is not None:
            try:
                gui.status_text = message
            except Exception:  # noqa: BLE001
                pass
        logger.info("%s", message)

    # -- input ----------------------------------------------------------- #
    def _active_page(self):
        if self.show_help:
            return self._pages.get("Help")
        current = self._current_tab()
        return self._pages.get(current) if current in ("Positions", "Distances", "FlexFit") else None

    def press(self, x: float, y: float, rect, double: bool = False) -> bool:
        """Route a press to the header, the tab strip, or whatever the open tab drew."""
        for bx, by, bw, bh, action in self._buttons:
            if bx <= x <= bx + bw and by <= y <= by + bh:
                self._act(action)
                return True
        if not self.show_help:
            before = self._current_tab()
            if self.tabs.press(x, y, *self._tab_box) is not None:
                after = self._current_tab()
                if after != before and self.cmd is not None:
                    # Through the command, so a tour waiting for this tab and
                    # the history both see it.
                    self.cmd.do(f"fps_circle , , {after}")
                self._bump()
                return True
        page = self._active_page()
        if page is not None and page.contains(x, y):
            self._pressed_page = page
            self._claim = True
            page.press(x, y, double)
            self._bump()
            return True
        current = self._current_tab()
        if self.show_help:
            return False
        if current == "JSON":
            editor = self._json_editor()
            editor.press(x, y, *self._json_box)
            self._dragging_json = True
            self._bump()
            return True
        if current != "Network":
            return False
        if self._combo_box[2] > 0.0:
            outcome = self.combo.press(x, y, *self._combo_box)
            if outcome.changed:
                self.dataset = self.combo.value
                self._apply_dataset()
                self._bump()
            if outcome.consumed:
                return True
        # A press on a dot selects that position -- and on it again, or on the
        # empty middle of the circle, clears it. Selection is what asks the
        # question the network exists for ("this one, measured against what?"),
        # so it holds until it is answered again; hover only glances.
        wanted = self._dot_at(x, y)
        if wanted is not None:
            return self.select(None if wanted == self.selected else wanted)
        if self.selected is not None and _inside(rect, x, y):
            return self.select(None)
        return False

    def double(self, x: float, y: float, rect) -> bool:
        """A double click: a table cell opens for typing."""
        return self.press(x, y, rect, double=True)

    def _dot_at(self, x: float, y: float):
        """Which position's dot is under ``(x, y)``, if any."""
        best, found = _HOVER_REACH ** 2, None
        for name, (dot_x, dot_y) in self._dots.items():
            gap = (x - dot_x) ** 2 + (y - dot_y) ** 2
            if gap <= best:
                best, found = gap, name
        return found

    def _act(self, action: str) -> None:
        """One of the buttons the panel itself drew."""
        if action == "apply_json":
            self.apply_json()
        elif action == "answer_yes":
            self.answer(True)
        elif action == "answer_no":
            self.answer(False)
        elif action == "help":
            self.show_help = not self.show_help
        elif action == "guide":
            self.run("tour fps_editor", lambda: None)
        elif action == "load":
            self.choose_file(tr("Open a labelling plan"), "open", tr(FPS_FILTER),
                             lambda path: self.run(f'fps_load "{path}"',
                                                   lambda: self.editor.load(path)))
        elif action == "save":
            if self.path:
                self.run(f'fps_save "{self.path}"', lambda: self.editor.save(self.path))
            else:
                self._act("save_as")
        elif action == "save_as":
            self.choose_file(tr("Save the labelling plan"), "save", tr(FPS_FILTER),
                             lambda path: self.run(f'fps_save "{path}"',
                                                   lambda: self.editor.save(path)))
        elif action == "clear":
            self.ask(tr("Clear every position, distance and dye cloud of the plan?"),
                     tr("Clear all"), "fps_clear", self.editor.clear)
        self._json_text = ""
        self._bump()

    def wants_keys(self) -> bool:
        """Whether a keystroke has somewhere to go here (the JSON text, a form field)."""
        if self.show_help:
            return False
        if self._current_tab() == "JSON":
            return True
        page = self._active_page()
        return self._claim or bool(page is not None and page.typing())

    def key(self, key: int, text: str = "", modifiers: int = 0) -> bool:
        """Typing goes to the JSON editor or the open form."""
        current = self._current_tab()
        if current == "JSON" and not self.show_help:
            handled = bool(self._json_editor().key(key, text, modifiers))
        else:
            page = self._active_page()
            handled = bool(page.key(key, text, modifiers)) if page is not None else False
        if handled:
            self._bump()
        return handled

    def drag(self, x: float, y: float, rect) -> bool:
        """Continue a drag in the open tab -- a selection, a scrollbar thumb, a slider."""
        current = self._current_tab()
        if current == "JSON" and self._dragging_json:
            self._json_editor().drag(x, y, *self._json_box)
            self._bump()
            return True
        if self._pressed_page is not None:
            self._pressed_page.drag(x, y)
            self._bump()
            return True
        return False

    def release(self) -> None:
        """Let go of whatever the drag held."""
        if self._dragging_json and self._json is not None:
            self._json.release()
        self._dragging_json = False
        if self._pressed_page is not None:
            self._pressed_page.release()
            self._pressed_page = None
            self._bump()

    def wheel(self, x: float, y: float, steps: int, rect) -> bool:
        """Scroll whichever form, table or editor is under the pointer."""
        page = self._active_page()
        if page is not None and page.contains(x, y):
            page.wheel(x, y, steps)
            self._bump()
            return True
        if self._current_tab() == "JSON" and not self.show_help:
            # Three lines a notch, as every editor scrolls -- and *always*
            # taken, so a notch over the text never reaches the camera behind
            # the window.
            self._json_editor().scroll(-int(steps) * 3)
            self._bump()
            return True
        return False

    def tooltip(self, x: float, y: float, rect):
        """What the header button or tab under the pointer does."""
        for bx, by, bw, bh, action in self._buttons:
            if bx <= x <= bx + bw and by <= y <= by + bh:
                for name, _label, tip in HEADER:
                    if name == action:
                        return tr(tip)
                return None
        tx, ty, tw, th = self._tab_box
        if tw > 0 and tx <= x <= tx + tw and ty <= y <= ty + th:
            index = min(int((x - tx) / (tw / len(TABS))), len(TABS) - 1)
            return tr(TAB_TIPS.get(TABS[index], ""))
        return None

    def hover(self, x: float, y: float, rect) -> bool:
        """Light up the position under the pointer -- here and in the 3-D view.

        Called for every pointer move, whether or not it is over this window,
        so leaving the panel puts the scene back. Which position is "under" the
        pointer is decided against the dots the last draw actually placed
        (:attr:`_dots`), because the layout follows the window's size. Over a
        form, the move goes to the form (its tooltips and hover).
        """
        page = self._active_page()
        if page is not None and rect is not None and _inside(rect, x, y):
            if page.hover(x, y):
                self._bump()
                return True
        wanted = None
        if rect is not None and _inside(rect, x, y) and self._current_tab() == "Network":
            wanted = self._dot_at(x, y)
        if wanted == self.hovered:
            return False
        self.hovered = wanted
        # With a position selected, the scene is showing the *selection* --
        # this one, its partners, the rest -- and a hover repainting it would
        # take that away for as long as the pointer moved. The circle still
        # follows the pointer; the structure keeps the answer.
        if self.selected is None:
            self._highlight(wanted)
        self._bump()
        return True
    def _bump(self) -> None:
        """Ask the chrome to repaint this window: its picture changed."""
        window = None
        if self._gui is not None:
            try:
                window = self._gui.window(self.KEY)
            except Exception:  # noqa: BLE001
                window = None
        if window is not None:
            window.body_revision += 1

    # -- the 3-D half ----------------------------------------------------- #
    def _show_selection(self) -> None:
        """Put the selection on the structure: magenta, cyan, grey.

        The selected position's dye cloud and mean bead go magenta, the ones it
        is measured against go cyan, everything else greys out, and the beads
        change *size* with it -- colour alone is hard to find in a scene of
        seventeen. The distances follow the same rule and get thicker with it,
        because a line's colour is two pixels wide and a network has a hundred
        of them.

        Nothing here is a second colour scheme: the three colours are the ones
        the circle draws with (:data:`SELECTED`, :data:`PARTNER`,
        :data:`MUTED`), in the 0..1 spelling the scene writes.
        """
        viewer = self.viewer
        if viewer is None:
            return
        try:
            self._remember_scene()
            if self.selected is None:
                self._restore_scene()
                viewer.update_view()
                return
            partners = self.partners(self.selected)

            for name in (self.model.positions if self.model else {}):
                if name == self.selected:
                    role, colour, scale = "selected", SELECTED, _BEAD_SELECTED
                elif name in partners:
                    role, colour, scale = "partner", PARTNER, _BEAD_PARTNER
                else:
                    role, colour, scale = "muted", MUTED, _BEAD_MUTED
                self._paint_position(name, colour, scale, _CLOUD_ALPHA[role])

            measurements = dict(getattr(viewer, "measurements", None) or {})
            touched = False
            for measurement_name, fields in measurements.items():
                if not isinstance(fields, dict):
                    continue
                pair = self._pair_of(measurement_name, fields)
                if not (set(pair) & set(self.model.positions if self.model else {})):
                    continue          # a line drawn by hand: not ours to paint
                if self.selected in pair:
                    colour, width = SELECTED, _LINE_W_SELECTED
                else:
                    colour, width = MUTED, _LINE_W
                measurements[measurement_name] = dict(
                    fields, color=_scene_colour(colour, 0.95), width=width
                )
                touched = True
            if touched:
                viewer.measurements = measurements
            viewer.update_view()
        except Exception:  # noqa: BLE001 - a highlight is not worth the frame
            logger.debug("fps_circle: could not show the selection", exc_info=True)

    def _paint_position(self, name: str, colour: tuple, scale: float,
                        alpha: float = 0.55) -> None:
        """Colour one position's dye cloud, and its mean bead's colour and size.

        *scale* multiplies the bead's own radius, which is remembered before
        anything is changed -- see :data:`_BEAD_SELECTED`.
        """
        viewer = self.viewer
        rgba = _scene_colour(colour, alpha)
        object_id = self._object_for(name)
        if object_id is None:
            return
        entry = viewer.objects.get(object_id)
        state = getattr(entry, "state", None)
        if state is None:
            return
        state.av_color = rgba
        state.volume_levels = [
            dict(level, color=rgba) for level in (state.volume_levels or [])
        ]
        mean_id = getattr(state, "av_mean_object_id", None)
        mean = viewer.objects.get(mean_id) if mean_id else None
        mean_state = getattr(mean, "state", None)
        if mean_state is None:
            return
        import numpy as np  # noqa: PLC0415

        mean_state.colors_per_atom_override = np.asarray(
            _scene_colour(colour, 1.0), dtype=float
        ).reshape(1, 4)
        # The bead's own radius: what makes the selected position findable in a
        # scene where every marker is the same size.
        stored = (self._restore.get("positions") or {}).get(name)
        original = None if stored is None else stored[5]
        if original is None:
            original = getattr(mean_state, "all_atom_radii", None)
        if original is None:
            return
        radius = float(np.asarray(original, dtype=float).ravel()[0]) * float(scale)
        mean_state.all_atom_radii = np.full(1, radius, dtype=float)
        atoms = getattr(mean_state, "atoms", None)
        if atoms is not None and "radius" in (atoms.dtype.names or ()):
            atoms["radius"] = radius

    def _remember_scene(self) -> None:
        """Snapshot what the selection is about to change, once."""
        if self._restore.get("positions") is not None:
            return
        viewer = self.viewer
        stored = {}
        for name in (self.model.positions if self.model else {}):
            object_id = self._object_for(name)
            entry = viewer.objects.get(object_id) if object_id else None
            state = getattr(entry, "state", None)
            if state is None:
                continue
            mean_id = getattr(state, "av_mean_object_id", None)
            mean_state = getattr(viewer.objects.get(mean_id), "state", None) if mean_id else None
            stored[name] = (
                object_id, state.av_color, list(state.volume_levels or []),
                mean_id,
                None if mean_state is None else getattr(mean_state, "colors_per_atom_override", None),
                None if mean_state is None else getattr(mean_state, "all_atom_radii", None),
            )
        self._restore["positions"] = stored
        self._restore["lines"] = {
            name: (fields.get("color"), fields.get("width"))
            for name, fields in (getattr(viewer, "measurements", None) or {}).items()
            if isinstance(fields, dict)
        }

    def _highlight(self, position_name) -> None:
        """Show in the scene what the pointer is on in the circle.

        A labelling position exists twice over: as a dye cloud with a mean
        position in the 3-D view, and as a dot on this rim. Hovering one and
        watching the other light up is the only thing that ties the abstract
        picture to the structure -- so the hover reaches the distance lines
        that touch the position (their label included, since the label is the
        measurement's) and the position's own dye cloud.

        Everything changed is recorded first and put back when the pointer
        moves on: a highlight that outlives the hover is a scene the user has
        to repair by hand.
        """
        viewer = self.viewer
        if viewer is None:
            return
        try:
            self._restore_scene()
            if position_name is None:
                return
            measurements = dict(getattr(viewer, "measurements", None) or {})
            touched = {}
            for name, fields in measurements.items():
                if not isinstance(fields, dict):
                    continue
                if position_name not in self._pair_of(name, fields):
                    continue
                touched[name] = fields.get("color")
                measurements[name] = dict(fields, color=_HIGHLIGHT_LINE)
            if touched:
                self._restore["measurements"] = touched
                viewer.measurements = measurements

            object_id = self._object_for(position_name)
            if object_id is not None:
                entry = viewer.objects.get(object_id)
                state = getattr(entry, "state", None)
                if state is not None:
                    self._restore["av"] = (object_id, state.av_color,
                                           list(state.volume_levels or []))
                    state.av_color = _HIGHLIGHT_RGBA
                    state.volume_levels = [
                        dict(level, color=_HIGHLIGHT_RGBA)
                        for level in (state.volume_levels or [])
                    ]
            viewer.update_view()
        except Exception:  # noqa: BLE001 - a highlight is not worth the frame
            logger.debug("fps_circle: could not highlight %r", position_name, exc_info=True)

    def _restore_scene(self) -> None:
        """Undo the last highlight, and the last selection."""
        viewer = self.viewer
        if viewer is None or not self._restore:
            return
        import numpy as np  # noqa: PLC0415

        stored = self._restore.pop("positions", None)
        if stored:
            for _name, record in stored.items():
                object_id, colour, levels, mean_id, override, radii = record
                state = getattr(viewer.objects.get(object_id), "state", None)
                if state is not None:
                    state.av_color = colour
                    state.volume_levels = levels
                mean_state = getattr(viewer.objects.get(mean_id), "state", None) if mean_id else None
                if mean_state is not None:
                    mean_state.colors_per_atom_override = (
                        None if override is None else np.asarray(override).copy()
                    )
                    if radii is not None:
                        mean_state.all_atom_radii = np.asarray(radii).copy()
                        atoms = getattr(mean_state, "atoms", None)
                        if atoms is not None and "radius" in (atoms.dtype.names or ()):
                            atoms["radius"] = float(np.asarray(radii).ravel()[0])
        lines = self._restore.pop("lines", None)
        if lines:
            current = dict(getattr(viewer, "measurements", None) or {})
            for name, (colour, width) in lines.items():
                if not isinstance(current.get(name), dict):
                    continue
                fields = dict(current[name])
                fields["color"] = colour
                if width is None:
                    fields.pop("width", None)
                else:
                    fields["width"] = width
                current[name] = fields
            viewer.measurements = current
        measurements = self._restore.pop("measurements", None)
        if measurements:
            current = dict(getattr(viewer, "measurements", None) or {})
            for name, colour in measurements.items():
                if name in current and isinstance(current[name], dict):
                    current[name] = dict(current[name], color=colour)
            viewer.measurements = current
        stored = self._restore.pop("av", None)
        if stored:
            object_id, colour, levels = stored
            entry = viewer.objects.get(object_id)
            state = getattr(entry, "state", None)
            if state is not None:
                state.av_color = colour
                state.volume_levels = levels

    def _pair_of(self, measurement_name: str, fields: dict) -> tuple:
        """The two positions a drawn distance joins.

        Asked of the measurement first (the loader records the pair), then of
        the document, and only then of the name. A real document names a
        distance after the experiment -- ``19-119_C1`` -- so reading the pair
        out of the name finds ``19-119`` and ``C1``, which are not positions:
        the hover highlighted the dye cloud and none of its lines.
        """
        pair = fields.get("positions_named")
        if isinstance(pair, (tuple, list)) and len(pair) == 2:
            return (str(pair[0]), str(pair[1]))
        declared = (self.model.distances if self.model else {}).get(measurement_name)
        if isinstance(declared, dict):
            return (str(declared.get("position1_name", "")),
                    str(declared.get("position2_name", "")))
        one, _, two = str(measurement_name).partition("_")
        return (one, two)

    def _object_for(self, position_name: str):
        """The scene object carrying this position's accessible volume."""
        viewer = self.viewer
        for object_id, entry in (getattr(viewer, "objects", None) or {}).items():
            state = getattr(entry, "state", None)
            av = getattr(state, "av", None)
            if av is None:
                continue
            if getattr(av, "position_name", "") == position_name:
                return object_id
            if str(getattr(entry, "name", "")) == position_name:
                return object_id
        return None

    def _legend(self, p, rect) -> None:
        """What the chord colours mean, in one row along the bottom."""
        y = rect.y + rect.h - _ROW - 2.0
        p.text(rect.x + _PAD, y, rect.w - 2 * _PAD, _ROW,
               ALIGN_VCENTER | ALIGN_LEFT, tr("chord: FRET efficiency"), style.DIM)
        width = 90.0
        left = rect.x + rect.w - width - _PAD - 30.0
        steps = 18
        for i in range(steps):
            p.fill_rect(left + width * i / steps, y + 3.0,
                        width / steps + 0.5, _ROW - 6.0, _heat(i / (steps - 1.0)))
        p.text(rect.x + rect.w - 30.0 - _PAD, y, 30.0, _ROW,
               ALIGN_VCENTER | ALIGN_RIGHT, "1.0", style.DIM)


class _Box:
    """A rectangle with the attribute names a panel body is handed."""

    __slots__ = ("x", "y", "w", "h")

    def __init__(self, x: float, y: float, w: float, h: float) -> None:
        self.x, self.y, self.w, self.h = float(x), float(y), float(w), float(h)


def _in_box(box, x: float, y: float) -> bool:
    """Whether ``(x, y)`` is inside a ``(x, y, w, h)`` tuple."""
    return bool(box[2] > 0.0 and box[0] <= x <= box[0] + box[2]
                and box[1] <= y <= box[1] + box[3])


def _inside(rect, x: float, y: float) -> bool:
    """Whether ``(x, y)`` is in a window body's rectangle."""
    return (float(rect.x) <= x < float(rect.x) + float(rect.w)
            and float(rect.y) <= y < float(rect.y) + float(rect.h))


def _position_colour(fields: dict) -> tuple:
    """A position's dot colour: its own ``av_color`` where the plan sets one."""
    colour = fields.get("av_color")
    if isinstance(colour, (list, tuple)) and len(colour) >= 3:
        try:
            return tuple(int(round(float(c) * 255)) for c in colour[:3]) + (255,)
        except (TypeError, ValueError):
            pass
    return (235, 205, 130, 255)


def make_fps_circle_panel(ctx):
    """Panel factory, for the registry."""
    return FpsCirclePanel(ctx.viewer, cmd=getattr(ctx, "cmd", None))
