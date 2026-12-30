"""Mouse interaction mode matrices and gesture bindings for ChiMOL.

This module provides a clean-room specification and implementation of mouse
interaction modes, gesture-to-action bindings, viewport status block layout,
and selection-level hierarchy navigation.

It defines the interaction vocabulary and interoperability contract for 3-button,
2-button, and 1-button mice across viewing, editing, motions, lights, and maestro
workflows. All labels and status grids match standard molecular graphics
expectations while maintaining a pure-Python, toolkit-free architecture.

MIT License.
"""
from __future__ import annotations

from typing import Any

from emtk.events import button_name, modifier_name

from chimol.i18n import mark

# =============================================================================
# BEHAVIOURAL SPECIFICATION & INTEROPERABILITY CONTRACT
# =============================================================================
#
# 1. Action Codes and Semantics:
#    - Camera Transformations:
#        rota  : Orbit / rotate camera view around current target center.
#        move  : Pan / translate camera in the viewing XY plane.
#        movz  : Dolly camera along Z axis (zoom distance).
#        slab  : Adjust front and back clipping planes symmetrically (slab depth).
#        movs  : Translate clipping slab along Z axis without changing depth.
#        mvsz  : Adjust slab depth and zoom camera simultaneously.
#        clip  : Adjust clipping planes interactively via mouse motion.
#        cent  : Center camera target and view on the clicked atom/residue.
#        orig  : Set rotation origin to the selected/clicked atom.
#    - Object & Selection Transformations:
#        roto  : Rotate active object around its own center.
#        movo  : Translate active object in XY plane.
#        mvoz  : Translate active object along Z axis.
#        rotf  : Rotate active fragment.
#        movf  : Translate active fragment.
#        mova  : Translate individual atom.
#        torf  : Adjust torsion angle around selected bond.
#        rotv  : Rotate state / view trajectory coordinate frame.
#        movv  : Translate state / view trajectory coordinate frame in XY.
#        mvvz  : Translate state / view trajectory coordinate frame in Z.
#        drgm  : Drag entire molecule.
#        drgo  : Drag object.
#    - Light Manipulations:
#        rotl  : Rotate light source orientation.
#        movl  : Translate light position in XY.
#        mvzl  : Translate light position in Z.
#    - Selection & Picking:
#        +/-   : Toggle selection state of atom/residue under cursor.
#        sele  : Create or replace active selection from clicked/boxed atoms.
#        box   : Drag a 2D bounding box to select atoms inside.
#        +box  : Add enclosed atoms to current selection via bounding box.
#        -box  : Remove enclosed atoms from current selection via bounding box.
#        pkat  : Pick atom and report identity / coordinates.
#        pk1   : Pick single atom and establish new selection marker.
#        pktb  : Pick atom to establish or edit bond connection.
#        pkbd  : Pick bond.
#    - UI Controls:
#        menu  : Open contextual popup menu for clicked atom/object.
#        none  : Unbound gesture; no operation.
#
# 2. Gesture to Action Mapping per Mode:
#    - three_button_viewing:
#        Left Drag           -> rota (orbit camera)
#        Middle Drag         -> move (pan camera)
#        Right Drag          -> movz (dolly camera)
#        Shift + Left Drag   -> +Box (add box selection)
#        Shift + Middle Drag -> -Box (remove box selection)
#        Shift + Right Drag  -> clip (adjust clipping)
#        Ctrl + Left Drag    -> move (pan camera)
#        Ctrl + Middle Drag  -> pkat (pick atom, no drag motion)
#        Ctrl + Right Drag   -> pk1 (pick single atom, no drag motion)
#        CtSh + Left Drag    -> Sele (box selection)
#        CtSh + Middle Drag  -> orig (set origin)
#        CtSh + Right Drag   -> clip (adjust clipping)
#        Alt + Left Drag     -> move (pan camera)
#        Wheel               -> slab (adjust slab depth)
#        Shift + Wheel       -> movs (translate slab)
#        Ctrl + Wheel        -> mvsz (slab and zoom)
#        CtSh + Wheel        -> movz (dolly zoom)
#        Single Left Click   -> +/- (toggle selection)
#        Ctrl / Alt + Left   -> cent (center on atom)
#        Single Middle Click -> cent (center on atom)
#        Single Right Click  -> menu (context menu)
#        Double Left Click   -> menu (context menu)
#        Double Right Click  -> pkat (pick atom)
#
#    - three_button_editing:
#        Left Drag           -> rota
#        Middle Drag         -> move
#        Right Drag          -> movz
#        Shift + Left Drag   -> roto (rotate object)
#        Shift + Middle Drag -> movo (translate object)
#        Shift + Right Drag  -> mvoz (translate object in Z)
#        Ctrl + Left Drag    -> torf (bond torsion)
#        Ctrl + Middle Drag  -> +/- (toggle selection)
#        Ctrl + Right Drag   -> pktb (pick to bond)
#        CtSh + Left Drag    -> mova (move atom)
#        CtSh + Middle Drag  -> orig (set origin)
#        CtSh + Right Drag   -> clip (adjust clipping)
#        Alt + Left Drag     -> move
#        Wheel bindings      -> same as viewing (slab, movs, mvsz, movz)
#        Single Left Click   -> pkat (pick atom)
#        Ctrl / Alt + Left   -> cent (center on atom)
#        Single Middle Click -> cent (center on atom)
#        Single Right Click  -> menu (context menu)
#        Double Left Click   -> torf (bond torsion)
#        Double Middle Click -> drgm (drag molecule)
#        Double Right Click  -> pktb (pick to bond)
#
#    - three_button_motions:
#        Left/Middle/Right   -> rota / move / movz
#        Shift + Drag        -> rotv / movv / mvvz (state / view motions)
#        Ctrl + Drag         -> torf / pkat / pktb
#        CtSh + Drag         -> mova / orig / clip
#        Alt + Left Drag     -> move
#        Wheel bindings      -> slab, movs, mvsz, movz
#        Clicks              -> same as editing
#
#    - three_button_lights:
#        Left/Middle/Right   -> rota / move / movz
#        Shift + Drag        -> rotl / movl / mvzl (light transformations)
#        Ctrl / CtSh / Alt   -> none
#        Wheel bindings      -> slab, movs, mvsz, movz
#        Clicks              -> Middle: cent; Right: menu; Alt+Left: cent
#
#    - three_button_maestro:
#        Left Drag           -> box (box select)
#        Middle Drag         -> rota (orbit)
#        Right Drag          -> move (pan)
#        Shift + Drag        -> +Box / -Box / clip
#        Ctrl + Drag         -> +/- / irtz / pk1
#        CtSh + Drag         -> Sele / orig / clip
#        Alt + Left Drag     -> move
#        Wheel               -> imvz (zoom distance)
#        Shift + Wheel       -> movs (translate slab)
#        Ctrl + Wheel        -> none
#        CtSh + Wheel        -> slab (slab depth)
#        Clicks              -> Left: sele; Shift+Left: +/-; Middle: cent;
#                               Right: menu; Alt+Left: cent;
#                               Double Left: menu; Double Right: pkat
#
#    - two_button_viewing:
#        Left / Right Drag   -> rota / movz (no middle button)
#        Shift + Drag        -> pk1 / clip
#        Ctrl + Drag         -> move / pkat
#        CtSh + Drag         -> sele / cent
#        Alt + Left Drag     -> move
#        Wheel               -> none
#        Clicks              -> Left: pkat; Right: menu; Alt+Left: cent;
#                               Double Left: menu; Double Right: cent
#
#    - two_button_selecting:
#        Left / Right Drag   -> rota / movz
#        Shift + Drag        -> +Box / -Box
#        Ctrl + Drag         -> +/- / pkat
#        CtSh + Drag         -> sele / cent
#        Alt + Left Drag     -> move
#        Wheel               -> none
#        Clicks              -> Left: +/-; Right: menu; Alt+Left: cent;
#                               Double Left: menu; Double Right: cent
#
#    - two_button_editing:
#        Left / Right Drag   -> rota / movz
#        Shift + Drag        -> pkat / clip
#        Ctrl + Drag         -> torf / pktb
#        CtSh + Drag         -> rotf / movf
#        Alt + Left Drag     -> move
#        Wheel               -> none
#        Clicks              -> same as two_button_viewing
#
#    - two_button_lights:
#        Left / Right Drag   -> rota / movz
#        Shift + Drag        -> rotl / mvzl
#        Ctrl + Drag         -> movl / none
#        CtSh + Drag         -> none / cent
#        Alt Drag            -> none
#        Wheel               -> none
#        Clicks              -> Alt+Left: cent; Right: menu;
#                               Double Left: menu; Double Right: cent
#
#    - one_button_viewing:
#        Left Drag           -> rota
#        Shift + Left Drag   -> +Box
#        Ctrl + Left Drag    -> movZ (dolly zoom)
#        CtSh + Left Drag    -> clip
#        Alt + Left Drag     -> move
#        AlSh + Left Drag    -> -Box
#        Wheel bindings      -> slab, movs, mvsz, movz
#        Clicks              -> Left: +/-; Ctrl+Left: menu; CtSh+Left: pkat;
#                               Alt+Left: cent; Double Left: menu
#
# 3. Public API Contract:
#    - action_for(mode, button, modifier) -> str:
#        Returns formatted display string for cell (or "-" if unassigned).
#    - rows_for(mode) -> list[tuple[str, list[str]]]:
#        Returns 6 status block rows with 4 column cells each.
#    - next_mode(mode, ring) -> str:
#        Returns subsequent mode name in ring cycle.
#    - modifier_of(modifiers) -> str:
#        Translates modifier flags to token string ("none", "shft", "ctrl", etc.).
#    - button_of(button) -> str:
#        Translates mouse button code to token ("l", "m", "r", or "").
#    - action_of(mode, button, modifiers) -> str:
#        Returns lowercase drag action code for button + modifiers in mode.
#    - click_action_of(mode, button, modifiers) -> str:
#        Returns lowercase single click action code.
#    - wheel_action_of(mode, modifiers) -> str:
#        Returns lowercase wheel action code.
#    - normalize_selection_level(level) -> str:
#        Converts integer or string identifier to one of SELECTION_LEVELS.
#    - next_selection_level(level) -> str:
#        Cycles to next hierarchy level in SELECTION_LEVELS.
# =============================================================================

#: User-facing presentation labels for action codes.
ACTION_LABELS: dict[str, str] = {
    "none": "-",
    "rota": mark("Rota"),
    "move": mark("Move"),
    "movz": mark("MovZ"),
    "movs": mark("MovS"),
    "mvsz": mark("MvSZ"),
    "mvzl": mark("MvZL"),
    "movl": mark("MovL"),
    "rotl": mark("RotL"),
    "roto": mark("RotO"),
    "movo": mark("MovO"),
    "mvoz": mark("MvOZ"),
    "rotf": mark("RotF"),
    "movf": mark("MovF"),
    "mvfz": mark("MvFZ"),
    "torf": mark("TorF"),
    "slab": mark("Slab"),
    "clip": mark("Clip"),
    "clpn": mark("ClpN"),
    "clpf": mark("ClpF"),
    "orig": mark("Orig"),
    "cent": mark("Cent"),
    "menu": mark("Menu"),
    "sele": mark("Sele"),
    "pkat": mark("PkAt"),
    "pk1": mark("Pk1"),
    "pkbd": mark("PkBd"),
    "pktb": mark("PkTB"),
    "+/-": "+/-",
    "+box": mark("+Box"),
    "-box": mark("-Box"),
    "box": mark("Box"),
    "+lb": mark("+lb"),
    "-lbx": mark("-lbX"),
    "+lbx": mark("+lbX"),
    "lbbx": mark("lbBx"),
    "+mb": mark("+mb"),
    "+rb": mark("+rb"),
    "lb": mark("lb"),
    "mb": mark("mb"),
    "rb": mark("rb"),
    "clik": mark("Clik"),
    "dgrt": mark("DgRt"),
    "dgmv": mark("DgMv"),
    "dgmz": mark("DgMZ"),
    "drgm": mark("DrgM"),
    "drgo": mark("DrgO"),
    "imsz": mark("ImSz"),
    "imvz": mark("ImVZ"),
    "irtz": mark("IrtZ"),
    "mova": mark("MovA"),
    "mvaz": mark("MvAZ"),
    "movv": mark("MovV"),
    "mvvz": mark("MvVZ"),
    "rotv": mark("RotV"),
    "rotz": mark("RotZ"),
    # Direct case aliases present in interop tables
    "+Box": mark("+Box"),
    "-Box": mark("-Box"),
    "Sele": mark("Sele"),
    "movZ": mark("MovZ"),
}

#: Mouse-mode configuration rings: ordered mode tuples cycled by user interaction.
MODE_RINGS: dict[str, tuple[str, ...]] = {
    "maestro": ("three_button_maestro",),
    "one_button": ("one_button_viewing",),
    "three_button": ("three_button_viewing", "three_button_editing"),
    "three_button_all_modes": (
        "three_button_editing",
        "three_button_motions",
        "three_button_viewing",
        "three_button_lights",
    ),
    "three_button_editing": ("three_button_editing", "three_button_viewing"),
    "three_button_motions": ("three_button_motions", "three_button_viewing"),
    "three_button_viewing": ("three_button_viewing", "three_button_editing"),
    "two_button": ("two_button_viewing", "two_button_selecting"),
    "two_button_editing": (
        "two_button_editing",
        "two_button_viewing",
        "two_button_selecting",
    ),
    "two_button_viewing": ("two_button_viewing", "two_button_selecting"),
}

#: Default ring to cycle through when none is explicitly configured.
DEFAULT_RING: str = "three_button"

#: Modifier rows of the in-viewport mouse block: (modifier_code, header_label).
MODIFIER_ROWS: tuple[tuple[str, str], ...] = (
    ("none", mark("& Keys")),
    ("shft", mark("Shft")),
    ("ctrl", mark("Ctrl")),
    ("ctsh", mark("CtSh")),
)

#: Click rows of the in-viewport mouse block: (click_prefix, header_label).
CLICK_ROWS: tuple[tuple[str, str], ...] = (
    ("single", mark("SnglClk")),
    ("double", mark("DblClk")),
)

#: Column descriptors of the in-viewport mouse block: (button_code, header_label).
BUTTON_COLUMNS: tuple[tuple[str, str], ...] = (
    ("l", "L"),
    ("m", "M"),
    ("r", "R"),
    ("w", mark("Wheel")),
)

#: User-facing descriptive names for each supported mouse mode.
MODE_NAMES: dict[str, str] = {
    "three_button_lights": mark("3-Button Lights"),
    "three_button_viewing": mark("3-Button Viewing"),
    "three_button_editing": mark("3-Button Editing"),
    "three_button_motions": mark("3-Button Motions"),
    "three_button_maestro": mark("3-Button Maestro"),
    "two_button_viewing": mark("2-Button Viewing"),
    "two_button_selecting": mark("2-Btn. Selecting"),
    "two_button_editing": mark("2-Button Editing"),
    "two_button_lights": mark("2-Button Lights"),
    "one_button_viewing": mark("1-Button Viewing"),
}

#: Gesture-to-action mapping table per mode: ``{mode: {(button_or_gesture, modifier): action}}``.
MODE_BINDINGS: dict[str, dict[tuple[str, str], str]] = {
    "three_button_lights": {
        ("l", "none"): "rota",
        ("m", "none"): "move",
        ("r", "none"): "movz",
        ("l", "shft"): "rotl",
        ("m", "shft"): "movl",
        ("r", "shft"): "mvzl",
        ("l", "ctrl"): "none",
        ("m", "ctrl"): "none",
        ("r", "ctrl"): "none",
        ("l", "ctsh"): "none",
        ("m", "ctsh"): "none",
        ("r", "ctsh"): "none",
        ("l", "alt"): "none",
        ("m", "alt"): "none",
        ("r", "alt"): "none",
        ("w", "none"): "slab",
        ("w", "shft"): "movs",
        ("w", "ctrl"): "mvsz",
        ("w", "ctsh"): "movz",
        ("double_left", "none"): "none",
        ("double_middle", "none"): "none",
        ("double_right", "none"): "none",
        ("single_left", "none"): "none",
        ("single_middle", "none"): "cent",
        ("single_right", "none"): "menu",
        ("single_left", "alt"): "cent",
    },
    "three_button_viewing": {
        ("l", "none"): "rota",
        ("m", "none"): "move",
        ("r", "none"): "movz",
        ("l", "shft"): "+Box",
        ("m", "shft"): "-Box",
        ("r", "shft"): "clip",
        ("l", "ctrl"): "move",
        ("m", "ctrl"): "pkat",
        ("r", "ctrl"): "pk1",
        ("l", "ctsh"): "Sele",
        ("m", "ctsh"): "orig",
        ("r", "ctsh"): "clip",
        ("l", "alt"): "move",
        ("m", "alt"): "none",
        ("r", "alt"): "none",
        ("w", "none"): "slab",
        ("w", "shft"): "movs",
        ("w", "ctrl"): "mvsz",
        ("w", "ctsh"): "movz",
        ("double_left", "none"): "menu",
        ("double_middle", "none"): "none",
        ("double_right", "none"): "pkat",
        ("single_left", "none"): "+/-",
        ("single_middle", "none"): "cent",
        ("single_right", "none"): "menu",
        ("single_left", "alt"): "cent",
        ("single_left", "ctrl"): "cent",
    },
    "three_button_editing": {
        ("l", "none"): "rota",
        ("m", "none"): "move",
        ("r", "none"): "movz",
        ("l", "shft"): "roto",
        ("m", "shft"): "movo",
        ("r", "shft"): "mvoz",
        ("l", "ctrl"): "torf",
        ("m", "ctrl"): "+/-",
        ("r", "ctrl"): "pktb",
        ("l", "ctsh"): "mova",
        ("m", "ctsh"): "orig",
        ("r", "ctsh"): "clip",
        ("l", "alt"): "move",
        ("m", "alt"): "none",
        ("r", "alt"): "none",
        ("w", "none"): "slab",
        ("w", "shft"): "movs",
        ("w", "ctrl"): "mvsz",
        ("w", "ctsh"): "movz",
        ("double_left", "none"): "torf",
        ("double_middle", "none"): "drgm",
        ("double_right", "none"): "pktb",
        ("single_left", "none"): "pkat",
        ("single_middle", "none"): "cent",
        ("single_right", "none"): "menu",
        ("single_left", "alt"): "cent",
        ("single_left", "ctrl"): "cent",
    },
    "three_button_motions": {
        ("l", "none"): "rota",
        ("m", "none"): "move",
        ("r", "none"): "movz",
        ("l", "shft"): "rotv",
        ("m", "shft"): "movv",
        ("r", "shft"): "mvvz",
        ("l", "ctrl"): "torf",
        ("m", "ctrl"): "pkat",
        ("r", "ctrl"): "pktb",
        ("l", "ctsh"): "mova",
        ("m", "ctsh"): "orig",
        ("r", "ctsh"): "clip",
        ("l", "alt"): "move",
        ("m", "alt"): "none",
        ("r", "alt"): "none",
        ("w", "none"): "slab",
        ("w", "shft"): "movs",
        ("w", "ctrl"): "mvsz",
        ("w", "ctsh"): "movz",
        ("double_left", "none"): "torf",
        ("double_middle", "none"): "drgm",
        ("double_right", "none"): "pktb",
        ("single_left", "none"): "pkat",
        ("single_middle", "none"): "cent",
        ("single_right", "none"): "menu",
        ("single_left", "alt"): "cent",
        ("single_left", "ctrl"): "cent",
    },
    "three_button_maestro": {
        ("l", "none"): "box",
        ("m", "none"): "rota",
        ("r", "none"): "move",
        ("l", "shft"): "+Box",
        ("m", "shft"): "-Box",
        ("r", "shft"): "clip",
        ("l", "ctrl"): "+/-",
        ("m", "ctrl"): "irtz",
        ("r", "ctrl"): "pk1",
        ("l", "ctsh"): "Sele",
        ("m", "ctsh"): "orig",
        ("r", "ctsh"): "clip",
        ("l", "alt"): "move",
        ("m", "alt"): "none",
        ("r", "alt"): "none",
        ("w", "none"): "imvz",
        ("w", "shft"): "movs",
        ("w", "ctrl"): "none",
        ("w", "ctsh"): "slab",
        ("double_left", "none"): "menu",
        ("double_middle", "none"): "none",
        ("double_right", "none"): "pkat",
        ("single_left", "none"): "sele",
        ("single_middle", "none"): "cent",
        ("single_right", "none"): "menu",
        ("single_left", "shft"): "+/-",
        ("single_left", "alt"): "cent",
    },
    "two_button_viewing": {
        ("l", "none"): "rota",
        ("m", "none"): "none",
        ("r", "none"): "movz",
        ("l", "shft"): "pk1",
        ("m", "shft"): "none",
        ("r", "shft"): "clip",
        ("l", "ctrl"): "move",
        ("m", "ctrl"): "none",
        ("r", "ctrl"): "pkat",
        ("l", "ctsh"): "sele",
        ("m", "ctsh"): "none",
        ("r", "ctsh"): "cent",
        ("l", "alt"): "move",
        ("m", "alt"): "none",
        ("r", "alt"): "none",
        ("w", "none"): "none",
        ("w", "shft"): "none",
        ("w", "ctrl"): "none",
        ("w", "ctsh"): "none",
        ("double_left", "none"): "menu",
        ("double_middle", "none"): "none",
        ("double_right", "none"): "cent",
        ("single_left", "none"): "pkat",
        ("single_middle", "none"): "none",
        ("single_right", "none"): "menu",
        ("single_left", "alt"): "cent",
    },
    "two_button_selecting": {
        ("l", "none"): "rota",
        ("m", "none"): "none",
        ("r", "none"): "movz",
        ("l", "shft"): "+Box",
        ("m", "shft"): "none",
        ("r", "shft"): "-Box",
        ("l", "ctrl"): "+/-",
        ("m", "ctrl"): "none",
        ("r", "ctrl"): "pkat",
        ("l", "ctsh"): "sele",
        ("m", "ctsh"): "none",
        ("r", "ctsh"): "cent",
        ("l", "alt"): "move",
        ("m", "alt"): "none",
        ("r", "alt"): "none",
        ("w", "none"): "none",
        ("w", "shft"): "none",
        ("w", "ctrl"): "none",
        ("w", "ctsh"): "none",
        ("double_left", "none"): "menu",
        ("double_middle", "none"): "none",
        ("double_right", "none"): "cent",
        ("single_left", "none"): "+/-",
        ("single_right", "none"): "menu",
        ("single_left", "alt"): "cent",
    },
    "two_button_editing": {
        ("l", "none"): "rota",
        ("m", "none"): "none",
        ("r", "none"): "movz",
        ("l", "shft"): "pkat",
        ("m", "shft"): "none",
        ("r", "shft"): "clip",
        ("l", "ctrl"): "torf",
        ("m", "ctrl"): "none",
        ("r", "ctrl"): "pktb",
        ("l", "ctsh"): "rotf",
        ("m", "ctsh"): "none",
        ("r", "ctsh"): "movf",
        ("l", "alt"): "move",
        ("m", "alt"): "none",
        ("r", "alt"): "none",
        ("w", "none"): "none",
        ("w", "shft"): "none",
        ("w", "ctrl"): "none",
        ("w", "ctsh"): "none",
        ("double_left", "none"): "menu",
        ("double_middle", "none"): "none",
        ("double_right", "none"): "cent",
        ("single_left", "none"): "pkat",
        ("single_middle", "none"): "none",
        ("single_right", "none"): "menu",
        ("single_left", "alt"): "cent",
    },
    "two_button_lights": {
        ("l", "none"): "rota",
        ("m", "none"): "none",
        ("r", "none"): "movz",
        ("l", "shft"): "rotl",
        ("m", "shft"): "none",
        ("r", "shft"): "mvzl",
        ("l", "ctrl"): "movl",
        ("m", "ctrl"): "none",
        ("r", "ctrl"): "none",
        ("l", "ctsh"): "none",
        ("m", "ctsh"): "none",
        ("r", "ctsh"): "cent",
        ("l", "alt"): "none",
        ("m", "alt"): "none",
        ("r", "alt"): "none",
        ("w", "none"): "none",
        ("w", "shft"): "none",
        ("w", "ctrl"): "none",
        ("w", "ctsh"): "none",
        ("double_left", "none"): "menu",
        ("double_middle", "none"): "none",
        ("double_right", "none"): "cent",
        ("single_left", "none"): "none",
        ("single_middle", "none"): "none",
        ("single_right", "none"): "menu",
        ("single_left", "alt"): "cent",
    },
    "one_button_viewing": {
        ("l", "none"): "rota",
        ("m", "none"): "none",
        ("r", "none"): "none",
        ("l", "shft"): "+Box",
        ("m", "shft"): "none",
        ("r", "shft"): "none",
        ("l", "ctrl"): "movZ",
        ("m", "ctrl"): "none",
        ("r", "ctrl"): "none",
        ("l", "ctsh"): "clip",
        ("m", "ctsh"): "none",
        ("r", "ctsh"): "none",
        ("l", "alt"): "move",
        ("m", "alt"): "none",
        ("r", "alt"): "none",
        ("l", "alsh"): "-Box",
        ("m", "alsh"): "none",
        ("r", "alsh"): "none",
        ("l", "ctal"): "none",
        ("m", "ctal"): "none",
        ("r", "ctal"): "none",
        ("l", "ctas"): "none",
        ("m", "ctas"): "none",
        ("r", "ctas"): "none",
        ("w", "none"): "slab",
        ("w", "shft"): "movs",
        ("w", "ctrl"): "mvsz",
        ("w", "ctsh"): "movz",
        ("double_left", "none"): "menu",
        ("double_middle", "none"): "none",
        ("double_right", "none"): "none",
        ("single_left", "none"): "+/-",
        ("single_middle", "none"): "none",
        ("single_right", "none"): "none",
        ("single_left", "shft"): "none",
        ("single_left", "ctrl"): "menu",
        ("single_left", "ctsh"): "pkat",
        ("single_left", "alt"): "cent",
        ("single_left", "alsh"): "none",
        ("single_left", "ctal"): "none",
        ("single_left", "ctas"): "none",
    },
}


def action_for(mode: str, button: str, modifier: str) -> str:
    """Return the display label for a specific mouse mode cell.

    Parameters
    ----------
    mode : str
        Target mouse mode name (key in :data:`MODE_BINDINGS`).
    button : str
        Button or gesture identifier (e.g. ``"l"``, ``"m"``, ``"r"``, ``"w"``,
        ``"single_left"``, ``"double_left"``).
    modifier : str
        Modifier code (e.g. ``"none"``, ``"shft"``, ``"ctrl"``, ``"ctsh"``, ``"alt"``).

    Returns
    -------
    str
        Human-readable action label (e.g. ``"Rota"``, ``"MovZ"``), or ``"-"``
        if unassigned.
    """
    bindings = MODE_BINDINGS.get(mode, {})
    action = bindings.get((button, modifier), "none")
    return ACTION_LABELS.get(action, ACTION_LABELS.get(action.lower(), action))


def rows_for(mode: str) -> list[tuple[str, list[str]]]:
    """Generate the status block rows for *mode* as ``(row_label, four_cell_labels)``.

    Parameters
    ----------
    mode : str
        Mode identifier to format.

    Returns
    -------
    list[tuple[str, list[str]]]
        List of pairs containing row header text and 4 column labels.
    """
    rows: list[tuple[str, list[str]]] = []
    for mod_code, mod_label in MODIFIER_ROWS:
        cell_labels = [action_for(mode, btn, mod_code) for btn, _col in BUTTON_COLUMNS]
        rows.append((mod_label, cell_labels))

    for prefix, click_label in CLICK_ROWS:
        click_cells = [
            action_for(mode, f"{prefix}_{btn_name}", "none")
            for btn_name in ("left", "middle", "right")
        ]
        # Click rows do not feature a wheel action; pad 4th column with empty string
        rows.append((click_label, click_cells + [""]))

    return rows


def next_mode(mode: str, ring: str = DEFAULT_RING) -> str:
    """Advance to the subsequent mouse mode within *ring*, wrapping around.

    Parameters
    ----------
    mode : str
        Current mode name.
    ring : str
        Ring identifier (defaults to :data:`DEFAULT_RING`).

    Returns
    -------
    str
        Next mode in the cycle, or *mode* if ring is empty.
    """
    modes = MODE_RINGS.get(ring) or MODE_RINGS.get(DEFAULT_RING) or ()
    if not modes:
        return mode
    if mode not in modes:
        return modes[0]
    idx = modes.index(mode)
    return modes[(idx + 1) % len(modes)]


def modifier_of(modifiers: Any) -> str:
    """Translate keyboard modifier flags to the standard modifier token string."""
    return modifier_name(modifiers)


def button_of(button: Any) -> str:
    """Translate a mouse button event identifier to a button token ('l', 'm', 'r') or empty string."""
    return button_name(button)


def action_of(mode: str, button: Any, modifiers: Any) -> str:
    """Resolve the active drag action code (lowercase) for a button and modifier set."""
    bname = button_of(button)
    if not bname:
        return "none"
    bindings = MODE_BINDINGS.get(mode, {})
    mname = modifier_of(modifiers)
    action = bindings.get((bname, mname), "none")
    return str(action).lower()


def click_action_of(mode: str, button: Any, modifiers: Any) -> str:
    """Resolve the action code for a discrete click (press and release without drag)."""
    bname = button_name(button)
    name_lookup = {"l": "left", "m": "middle", "r": "right"}
    button_suffix = name_lookup.get(bname)
    if button_suffix is None:
        return "none"
    bindings = MODE_BINDINGS.get(mode, {})
    mname = modifier_of(modifiers)
    action = bindings.get((f"single_{button_suffix}", mname), "none")
    return str(action).lower()


def wheel_action_of(mode: str, modifiers: Any) -> str:
    """Resolve the action code for a mouse wheel roll under the given modifier flags."""
    bindings = MODE_BINDINGS.get(mode, {})
    mname = modifier_of(modifiers)
    action = bindings.get(("w", mname), "none")
    return str(action).lower()


#: Selection hierarchy granularity levels supported by viewport pick interaction.
SELECTION_LEVELS: tuple[str, ...] = (
    mark("Atoms"),
    mark("Residues"),
    mark("Chains"),
    mark("Objects"),
)


def normalize_selection_level(level: Any) -> str:
    """Normalize input selection level identifier to one of :data:`SELECTION_LEVELS`.

    Parameters
    ----------
    level : Any
        Candidate level identifier (string or numeric code 0..5).

    Returns
    -------
    str
        Canonical selection level name, defaulting to ``"Residues"``.
    """
    text = str(level).strip()
    if text.isdigit():
        # Map legacy numeric codes: 0=Atoms, 1=Residues, 2=Chains, 3=Segments, 4=Objects, 5=Molecules
        return {
            "0": "Atoms",
            "1": "Residues",
            "2": "Chains",
            "3": "Chains",
            "4": "Objects",
            "5": "Objects",
        }.get(text, "Residues")

    lowered = text.lower()
    for name in SELECTION_LEVELS:
        if lowered == name.lower():
            return name
    return "Residues"


def next_selection_level(level: Any) -> str:
    """Cycle to the subsequent hierarchy level in :data:`SELECTION_LEVELS`, wrapping around."""
    current = normalize_selection_level(level)
    idx = SELECTION_LEVELS.index(current)
    return SELECTION_LEVELS[(idx + 1) % len(SELECTION_LEVELS)]
