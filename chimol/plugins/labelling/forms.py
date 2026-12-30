"""The labelling plan's editing tabs: view specs over :class:`~.editor.FpsEditor`.

The Positions, Distances and FlexFit tabs are declared as AutoForm view specs
(``views/fps_*.view.json``) and drawn by :func:`emtk.view_form.draw_form` inside
an :class:`emtk.app.ImApp` -- one per tab, hosted in the labelling window's
body (:class:`FormPage`). This module is what a spec reads: one small object
per tab exposing the editor's rows and the selected record's fields as
attributes, and each button's action as a method.

A button runs a **command** (``fps_compute``, ``fps_delete A132``...), not the
editor method behind it: every route through chimol ends in a command, so a
guided tour that waits for ``fps_compute`` is satisfied by the button, the menu
and the prompt alike, and a session's history replays what the buttons did. A
field edited in a form writes the editor directly -- the same rule the settings
panel follows: typing a linker length is not a line of history.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Callable

from chimol.i18n import tr

from .editor import (
    ALL_DISTANCES,
    DISTANCE_DEFAULTS,
    DISTANCE_TYPE_NAMES,
    DYE_MODELS,
    FIELD_GROUPS,
    available_fields,
    colour_from_hex,
    hex_colour,
)

logger = logging.getLogger(__name__)

__all__ = ["FormPage", "PositionsView", "DistancesView", "FlexFitView", "positions_spec",
           "load_spec"]

VIEWS = Path(__file__).with_name("views")


def load_spec(name: str) -> dict:
    """A shipped view spec by file name."""
    return json.loads((VIEWS / name).read_text(encoding="utf-8"))


def _quote(text: Any) -> str:
    """An argument for a command line: quoted when it holds a separator or a space."""
    text = str(text)
    if any(ch in text for ch in ", \t\"'") or not text:
        return '"' + text.replace('"', "'") + '"'
    return text


def field_sections(group: str) -> list[dict]:
    """The spec rows of one :data:`~.editor.FIELD_GROUPS` group, from :data:`~.editor.POSITION_FIELDS`."""
    out = []
    for row in available_fields():
        if row["group"] != group:
            continue
        if row["kind"] == "toggle":
            section = {"type": "toggle", "attr": row["key"], "label": row["label"],
                       "description": row["description"]}
        else:
            section = {"type": "value", "attr": row["key"], "kind": row["kind"],
                       "label": row["label"], "description": row["description"]}
            if row["kind"] in ("float", "int"):
                section["style"] = "spin"
                for key in ("minimum", "maximum", "step", "decimals"):
                    if key in row:
                        section[key] = row[key]
        out.append(section)
    return out


def positions_spec() -> dict:
    """The Positions tab: the shipped spec, with the field panels generated from the field table."""
    spec = load_spec("fps_positions.view.json")
    selected = next(s for s in spec["sections"] if s.get("title") == "Selected position")
    for key, title, description, collapsed in FIELD_GROUPS:
        sections = field_sections(key)
        if sections:
            selected["sections"].append({
                "type": "panel", "title": title, "n_col": 3, "collapsible": True,
                "collapsed": collapsed, "description": description, "sections": sections,
            })
    return spec


def _with(options, current) -> list[str]:
    """The choices, with the current value among them (a typed value stays visible)."""
    out = [str(o) for o in options]
    if str(current) not in out and str(current) != "":
        out.append(str(current))
    return out


class _View:
    """What every tab's spec reads: the editor, and a way to run a command."""

    def __init__(self, panel) -> None:
        object.__setattr__(self, "panel", panel)

    @property
    def ed(self):
        return self.panel.editor

    def enabled(self, name: str) -> bool:
        return True

    def run(self, line: str, direct: Callable[[], Any]) -> None:
        """Run *line* as a command when there is a command layer, else *direct*."""
        self.panel.run(line, direct)


class PositionsView(_View):
    """The Positions tab: the toolbar, the table, and the selected position's fields."""

    #: The rows selected in the table (ctrl/shift-click): its ``selection_attr``.
    picked_rows: list = []
    fetch_id = ""

    def __init__(self, panel) -> None:
        super().__init__(panel)
        object.__setattr__(self, "picked_rows", [])
        object.__setattr__(self, "fetch_id", "")

    # -- the table -------------------------------------------------------- #
    def table_selection(self) -> dict:
        return {"pos_rows": self.ed.selected_pos}

    def pos_rows(self):
        return self.ed.position_rows()

    @property
    def av_message(self) -> str:
        return self.ed.av_message

    @property
    def has_position(self) -> bool:
        return bool(self.ed.selected_pos) and self.ed.position(self.ed.selected_pos) is not None

    def picked(self) -> list[str]:
        """The selected rows that still exist, in table order; the current row when none is."""
        names = [r["row"] for r in self.picked_rows
                 if isinstance(r, dict) and self.ed.position(r["row"]) is not None]
        if names:
            return names
        rid = self.ed.selected_pos
        return [rid] if rid and self.ed.position(rid) is not None else []

    def select_row(self, record) -> None:
        self.ed.selected_pos = record["row"] if isinstance(record, dict) else ""
        self.panel.select(self.ed.selected_pos if not self.ed.is_draft(self.ed.selected_pos) else None)

    def edit_row(self, record, key: str, value) -> None:
        field = {"show": "visible", "name": "name", "chain": "chain_identifier",
                 "res": "residue_seq_number", "atom": "atom_name"}.get(key)
        if field is None or not isinstance(record, dict):
            return
        rid = record["row"]
        self.ed.selected_pos = rid
        if field == "name" and not self.ed.is_draft(rid):
            self.run(f"fps_rename {_quote(rid)}, {_quote(value)}",
                     lambda: self.ed.rename_position(rid, value))
        else:
            self.ed.set_position(rid, field, value)

    def delete_row(self, record) -> None:
        self.delete_rows()

    # -- the buttons ------------------------------------------------------ #
    def enabled(self, name: str) -> bool:
        if name in ("delete_rows", "browse_pdb"):
            return bool(self.picked())
        if name == "delete_avs":
            return any(self.ed.av_object(n) for n in self.picked())
        if name in ("res_prev", "res_next"):
            return self.has_position and bool(self.ed.structure_path(self.ed.selected_pos))
        if name == "save_mrc":
            return any(self.ed.av_object(n) for n in self.ed.position_names)
        if name == "compute":
            return bool(self.ed.position_names)
        return True

    def add_row(self) -> None:
        self.run("fps_position", self.ed.add_position_row)

    def delete_rows(self) -> None:
        names = self.picked()
        if not names:
            return
        drafts = [n for n in names if self.ed.is_draft(n)]
        if drafts:
            self.ed.delete_positions(drafts)
        named = [n for n in names if not self.ed.is_draft(n)]
        if not named:
            return
        distances = sorted({d for n in named for d in self.ed.doc.distances_referencing(n)})
        text = (tr("Remove {names} and the {n} distance(s) that use them?").format(
                    names=", ".join(named), n=len(distances)) if distances
                else tr("Remove {names}?").format(names=", ".join(named)))
        line = "fps_delete " + " ".join(_quote(n) for n in named)
        self.panel.ask(text, tr("Remove"), line, lambda: self.ed.delete_positions(named))

    def delete_avs(self) -> None:
        names = [n for n in self.picked() if not self.ed.is_draft(n)]
        line = "fps_delete " + " ".join(_quote(n) for n in names) + ", av"
        self.run(line, lambda: self.ed.delete_avs(names))

    def browse_pdb(self) -> None:
        rid = self.ed.selected_pos
        self.panel.choose_file(
            tr("Open PDB file"), "open", tr("PDB (*.pdb *.ent);;All files (*.*)"),
            lambda path: self.run(f"fps_structure {_quote(rid)}, {_quote(path)}",
                                  lambda: self.ed.set_structure(rid, path)))

    def fetch_pdb(self) -> None:
        pdb_id = str(self.fetch_id).strip()
        if not pdb_id:
            self.ed.say(tr("Type a PDB ID first (4 characters, such as 148L)."), True)
            return
        rid = self.ed.selected_pos if self.has_position else ""
        self.run(f"fps_structure {_quote(rid)}, {pdb_id}",
                 lambda: self.ed.set_structure(rid, pdb_id))

    def attach_sele(self) -> None:
        rid = self.ed.selected_pos if self.has_position and not self.ed.is_draft(self.ed.selected_pos) else ""
        self.run(f"fps_attach {_quote(rid)}, sele", lambda: None)

    def _step(self, step: int) -> None:
        rid = self.ed.selected_pos
        self.run(f"fps_step {_quote(rid)}, {step}", lambda: self.ed.step_residue(rid, step))

    def res_prev(self) -> None:
        self._step(-1)

    def res_next(self) -> None:
        self._step(1)

    def compute(self) -> None:
        self.run("fps_compute", self.ed.compute)

    def save_mrc(self) -> None:
        picked = [n for n in self.picked_rows if isinstance(n, dict)]
        names = [r["row"] for r in picked if self.ed.av_object(r["row"])] or \
            [n for n in self.ed.position_names if self.ed.av_object(n)]
        if not names:
            return
        if len(names) == 1:
            title, mode = tr("Save the accessible volume as MRC"), "save"
        else:
            title, mode = tr("Folder for {n} MRC maps").format(n=len(names)), "folder"
        suffix = ", " + " ".join(_quote(n) for n in names)
        self.panel.choose_file(
            title, mode, tr("MRC map (*.mrc);;All files (*.*)"),
            lambda path: self.run(f"fps_mrc {_quote(path)}{suffix}",
                                  lambda: self.ed.write_mrc(names, path)))

    # -- the selected position -------------------------------------------- #
    def _get(self, key: str, default: Any = "") -> Any:
        return self.ed.position_field(self.ed.selected_pos, key, default)

    def _set(self, key: str, value: Any) -> None:
        if self.has_position:
            self.ed.set_position(self.ed.selected_pos, key, value)

    @property
    def p_pdb(self) -> str:
        return str(self._get("pdb_path") or self._get("pdb_id") or "")

    @p_pdb.setter
    def p_pdb(self, value: str) -> None:
        rid = self.ed.selected_pos
        value = str(value).strip()
        if value and value != self.p_pdb:
            self.run(f"fps_structure {_quote(rid)}, {_quote(value)}",
                     lambda: self.ed.set_structure(rid, value))

    @property
    def p_chain(self) -> str:
        return str(self._get("chain_identifier"))

    @p_chain.setter
    def p_chain(self, value) -> None:
        self._set("chain_identifier", value)

    @property
    def p_res(self) -> str:
        return str(self._get("residue_seq_number"))

    @p_res.setter
    def p_res(self, value) -> None:
        self._set("residue_seq_number", value)

    @property
    def p_atom(self) -> str:
        return str(self._get("atom_name"))

    @p_atom.setter
    def p_atom(self, value) -> None:
        self._set("atom_name", value)

    @property
    def p_preset(self) -> str:
        return str(self._get("dye_preset") or "Custom")

    @p_preset.setter
    def p_preset(self, value) -> None:
        self._set("dye_preset", value)

    @property
    def p_model(self) -> str:
        return str(self._get("simulation_type") or "AV1")

    @p_model.setter
    def p_model(self, value) -> None:
        self._set("simulation_type", value)

    @property
    def p_color(self) -> str:
        return hex_colour(self.ed.colour_of(self.ed.selected_pos))

    @p_color.setter
    def p_color(self, value) -> None:
        try:
            alpha = float(self.ed.colour_of(self.ed.selected_pos)[3])
            self._set("av_color", colour_from_hex(str(value), alpha))
        except (TypeError, ValueError):
            self.ed.say(tr("Not a colour: {value}").format(value=value), True)

    def chain_options(self) -> list[str]:
        return _with(self.ed.chains(self.ed.structure_path(self.ed.selected_pos)), self.p_chain)

    def residue_options(self) -> list[str]:
        path = self.ed.structure_path(self.ed.selected_pos)
        return _with([str(r) for r in self.ed.residues(path, self.p_chain)], self.p_res)

    def atom_options(self) -> list[str]:
        path = self.ed.structure_path(self.ed.selected_pos)
        return _with(self.ed.atoms(path, self.p_chain, self.p_res), self.p_atom)

    def preset_options(self) -> list[str]:
        from .dyes import preset_names  # noqa: PLC0415

        return _with(["Custom", *preset_names()], self.p_preset)

    def model_options(self) -> list[str]:
        return _with(DYE_MODELS, self.p_model)

    def __getattr__(self, name: str):
        if any(row["key"] == name for row in available_fields()):
            return self._get(name)
        raise AttributeError(name)

    def __setattr__(self, name: str, value) -> None:
        if any(row["key"] == name for row in available_fields()):
            self._set(name, value)
        else:
            object.__setattr__(self, name, value)


class DistancesView(_View):
    """The Distances tab: toolbar, scoring groups, table, and the selected distance."""

    picked_rows: list = []
    new_set = ""

    def __init__(self, panel) -> None:
        super().__init__(panel)
        object.__setattr__(self, "picked_rows", [])
        object.__setattr__(self, "new_set", "")

    def dist_rows(self):
        return self.ed.distance_rows()

    def table_selection(self) -> dict:
        return {"dist_rows": self.ed.selected_dist}

    @property
    def has_distance(self) -> bool:
        return bool(self.ed.selected_dist) and self.ed.distance(self.ed.selected_dist) is not None

    def picked(self) -> list[str]:
        names = [r["row"] for r in self.picked_rows
                 if isinstance(r, dict) and self.ed.distance(r["row"]) is not None]
        if names:
            return names
        rid = self.ed.selected_dist
        return [rid] if rid and self.ed.distance(rid) is not None else []

    def select_row(self, record) -> None:
        self.ed.selected_dist = record["row"] if isinstance(record, dict) else ""

    def edit_row(self, record, key: str, value) -> None:
        if not isinstance(record, dict):
            return
        rid = record["row"]
        if key == "show":
            self.ed.set_distance(rid, "visible", value)
        elif key == "name" and not self.ed.is_draft(rid):
            self.run(f"fps_rename {_quote(rid)}, {_quote(value)}, distance",
                     lambda: self.ed.set_distance(rid, "name", value))

    def delete_row(self, record) -> None:
        self.delete_dists()

    def enabled(self, name: str) -> bool:
        if name == "delete_dists":
            return bool(self.picked())
        if name == "remove_set":
            return self.ed.score_filter in self.ed.doc.score_sets
        if name == "load_distribution":
            return self.has_distance and self.d_type == "pRDA"
        if name == "add_set":
            return bool(str(self.new_set).strip())
        return True

    def add_dist(self) -> None:
        self.run("fps_distance", self.ed.add_distance_row)

    def delete_dists(self) -> None:
        names = self.picked()
        drafts = [n for n in names if self.ed.is_draft(n)]
        if drafts:
            self.ed.delete_distances(drafts)
        named = [n for n in names if not self.ed.is_draft(n)]
        if not named:
            return
        line = "fps_delete " + " ".join(_quote(n) for n in named) + ", distance"
        self.panel.ask(tr("Remove the distance(s) {names}?").format(names=", ".join(named)),
                       tr("Remove"), line, lambda: self.ed.delete_distances(named))

    def add_set(self) -> None:
        name = str(self.new_set).strip()
        object.__setattr__(self, "new_set", "")
        self.run(f"fps_score_set {_quote(name)}", lambda: self.ed.add_score_set(name))

    def remove_set(self) -> None:
        name = self.ed.score_filter
        self.panel.ask(tr("Remove the scoring group {name}? Its distances stay.").format(name=name),
                       tr("Remove"), f"fps_score_set {_quote(name)}, remove",
                       lambda: self.ed.remove_score_set(name))

    def load_distribution(self) -> None:
        rid = self.ed.selected_dist
        self.panel.choose_file(
            tr("DA distance distribution (R_DA, p(R_DA))"), "open",
            tr("CSV / text (*.csv *.txt *.dat);;All files (*.*)"),
            lambda path: self.run(f"fps_distribution {_quote(rid)}, {_quote(path)}",
                                  lambda: self.ed.load_distribution(rid, path)))

    # -- the filter ---------------------------------------------------------- #
    @property
    def score_filter(self) -> str:
        current = self.ed.score_filter
        return current if current in self.ed.doc.score_sets else tr(ALL_DISTANCES)

    @score_filter.setter
    def score_filter(self, value) -> None:
        self.ed.set_score_filter(str(value))

    def filter_options(self) -> list[str]:
        return [tr(ALL_DISTANCES), *self.ed.score_set_names]

    # -- the selected distance ------------------------------------------- #
    def _params(self) -> dict:
        return self.ed.distance(self.ed.selected_dist) or {}

    def _set(self, key: str, value) -> None:
        if self.has_distance:
            self.ed.set_distance(self.ed.selected_dist, key, value)

    @property
    def d_label1(self) -> str:
        return str(self._params().get("position1_name", ""))

    @d_label1.setter
    def d_label1(self, value) -> None:
        self._set("position1_name", str(value))

    @property
    def d_label2(self) -> str:
        return str(self._params().get("position2_name", ""))

    @d_label2.setter
    def d_label2(self, value) -> None:
        self._set("position2_name", str(value))

    @property
    def d_type(self) -> str:
        return DISTANCE_TYPE_NAMES.get(self._params().get("distance_type", "RDAMean"), "dRDA")

    @d_type.setter
    def d_type(self, value) -> None:
        self._set("type", str(value))

    @property
    def d_set(self) -> str:
        return self.ed.distance_set(self.ed.selected_dist) if self.has_distance else ""

    @d_set.setter
    def d_set(self, value) -> None:
        self._set("score_set", str(value))

    def label_options(self) -> list[str]:
        return ["", *self.ed.position_names]

    def set_options(self) -> list[str]:
        return ["", *self.ed.score_set_names]

    def __getattr__(self, name: str):
        if name in DISTANCE_DEFAULTS:
            value = self._params().get(name, DISTANCE_DEFAULTS[name])
            return float(value) if isinstance(value, (int, float)) else DISTANCE_DEFAULTS[name]
        raise AttributeError(name)

    def __setattr__(self, name: str, value) -> None:
        if name in DISTANCE_DEFAULTS:
            self._set(name, value)
        else:
            object.__setattr__(self, name, value)


class FlexFitView(_View):
    """The FlexFit tab: the sets, and the residues and bonds of the shown one."""

    new_flex = ""

    def __init__(self, panel) -> None:
        super().__init__(panel)
        object.__setattr__(self, "new_flex", "")

    def res_rows(self):
        return self.ed.flexfit_rows()[0]

    def bond_rows(self):
        return self.ed.flexfit_rows()[1]

    @property
    def flex_set(self) -> str:
        self.ed.flexfit_entry()
        return self.ed.flexfit_set

    @flex_set.setter
    def flex_set(self, value) -> None:
        self.ed.select_flexfit_set(str(value))

    def set_options(self) -> list[str]:
        return self.ed.flexfit_names or [""]

    def enabled(self, name: str) -> bool:
        has_set = bool(self.ed.flexfit_names)
        if name == "add_flex_set":
            return bool(str(self.new_flex).strip())
        if name in ("remove_flex_set", "add_residue", "add_bond"):
            return has_set
        if name == "remove_residue":
            return has_set and self.ed.selected_residue >= 0
        if name == "remove_bond":
            return has_set and self.ed.selected_bond >= 0
        return True

    def _set_name(self) -> str:
        self.ed.flexfit_entry()
        return self.ed.flexfit_set

    def add_flex_set(self) -> None:
        name = str(self.new_flex).strip()
        object.__setattr__(self, "new_flex", "")
        self.run(f"fps_flexfit {_quote(name)}", lambda: self.ed.add_flexfit_set(name))

    def remove_flex_set(self) -> None:
        name = self._set_name()
        self.run(f"fps_flexfit {_quote(name)}, remove", lambda: self.ed.remove_flexfit_set(name))

    def add_residue(self) -> None:
        name = self._set_name()
        self.run(f"fps_flexfit {_quote(name)}, residue", self.ed.add_flexfit_residue)

    def remove_residue(self) -> None:
        name, index = self._set_name(), self.ed.selected_residue
        self.run(f"fps_flexfit {_quote(name)}, remove_residue, {index}",
                 lambda: self.ed.remove_flexfit_residue(index))

    def add_bond(self) -> None:
        name = self._set_name()
        self.run(f"fps_flexfit {_quote(name)}, bond", self.ed.add_flexfit_bond)

    def remove_bond(self) -> None:
        name, index = self._set_name(), self.ed.selected_bond
        self.run(f"fps_flexfit {_quote(name)}, remove_bond, {index}",
                 lambda: self.ed.remove_flexfit_bond(index))

    def select_residue(self, record) -> None:
        self.ed.selected_residue = record["row"] if isinstance(record, dict) else -1

    def select_bond(self, record) -> None:
        self.ed.selected_bond = record["row"] if isinstance(record, dict) else -1

    def edit_residue(self, record, key, value) -> None:
        self.ed.edit_flexfit_residue(record["row"], key, value)

    def edit_bond(self, record, key, value) -> None:
        self.ed.edit_flexfit_bond(record["row"], key, value)

    def delete_residue(self, record) -> None:
        self.ed.remove_flexfit_residue(record["row"])

    def delete_bond(self, record) -> None:
        self.ed.remove_flexfit_bond(record["row"])


class FormPage:
    """One spec over one view, drawn by an :class:`emtk.app.ImApp` in a box of the window.

    The page fills the box it is given (its viewport is the box) and hears the
    pointer and the keyboard routed to it; :attr:`rects` are its named controls
    as the last frame drew them, in the window's coordinates -- what a guided
    tour rings and a test presses.
    """

    def __init__(self, spec: dict, view: Any) -> None:
        from emtk.app import ImApp  # noqa: PLC0415
        from emtk.view_form import FormState  # noqa: PLC0415

        self.spec = spec
        self.view = view
        self.state = FormState()
        self.app = ImApp(gui=self._gui)
        self.box = (0.0, 0.0, 0.0, 0.0)
        self._pointer = (0.0, 0.0)

    @property
    def rects(self) -> dict:
        return self.state.rects

    def _gui(self) -> None:
        from emtk import im  # noqa: PLC0415
        from emtk.i18n import use_domain  # noqa: PLC0415
        from emtk.view_form import draw_form  # noqa: PLC0415

        viewport = im.get_main_viewport()
        box = (*viewport.pos, *viewport.size)
        flags = (im.WindowFlags.NO_TITLE_BAR | im.WindowFlags.NO_MOVE
                 | im.WindowFlags.NO_RESIZE | im.WindowFlags.NO_SAVED_SETTINGS)
        self.state.rects.clear()
        im.begin(f"##fps-form-{id(self)}", box, flags=flags)
        try:
            # Inside a scrolling child: a form taller than the window (a
            # position with Simulation and Advanced unfolded, at 800x600) is
            # scrolled with the wheel rather than cut off at the window's foot.
            im.begin_child(f"##fps-form-scroll-{id(self)}")
            try:
                with use_domain("chimol"):
                    draw_form(self.spec, self.view, self.state)
            finally:
                im.end_child()
        finally:
            im.end()

    def draw(self, p, x: float, y: float, w: float, h: float) -> None:
        self.box = (x, y, w, h)
        self._sync_selection()
        self.app.draw(p, x, y, w, h)

    def _sync_selection(self) -> None:
        """Show the editor's current row selected in its table.

        A row chosen by a command (``fps_step``, Add Row, a pick in the circle)
        is the row the form below edits, so the table has to say which one it is.
        """
        wanted = getattr(self.view, "table_selection", None)
        if not callable(wanted):
            return
        for source, key in (wanted() or {}).items():
            binding = self.state.tables.get(source)
            control = getattr(binding, "control", None)
            if control is None or not key or control.selected_key == key \
                    or key in getattr(control, "also_selected", ()):
                continue
            binding.refresh()
            control.select_key(key)

    def contains(self, x: float, y: float) -> bool:
        bx, by, bw, bh = self.box
        return bw > 0 and bx <= x < bx + bw and by <= y < by + bh

    def press(self, x: float, y: float, double: bool = False) -> bool:
        self._pointer = (x, y)
        self.app.press(x, y, clicks=2 if double else 1)
        return True

    def drag(self, x: float, y: float) -> bool:
        self._pointer = (x, y)
        self.app.drag(x, y)
        return True

    def release(self) -> None:
        self.app.release()

    def hover(self, x: float, y: float) -> bool:
        self._pointer = (x, y)
        self.app.hover(x, y)
        return True

    def wheel(self, x: float, y: float, steps: int) -> bool:
        self.app.wheel(x, y, steps)
        return True

    def key(self, key: int, text: str = "", modifiers: int = 0) -> bool:
        return bool(self.app.key(key, text, modifiers))

    def typing(self) -> bool:
        io = getattr(self.app, "io", None)
        return bool(getattr(io, "want_text_input", False) or getattr(io, "want_capture_keyboard", False))

    @property
    def wants_frame(self) -> bool:
        return bool(getattr(self.app, "wants_frame", False))

