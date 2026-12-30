"""The menu bar and the toolbar, loaded from ``ui/data/menus.json`` -- as data.

Why a config file
-----------------
The menus were tuples written in this module, which put the *content* of the
bar in the same place as the machinery that loads it -- and made "add an
entry" a code change in engine code. The bar is configuration: it says which
commands exist at which shelf, and it belongs in the same place the presets
(``ui/data/presets.json``) and the appearance spec
(``ui/data/appearance.view.json``) already live. ``ui/data/menus.json`` is that
file; this module reads it and hands back the same names every consumer
already imports, so nothing downstream changes.

Three sections are **generated, not listed**, because they are data that
lives somewhere better and a copy here would be the copy that goes stale:

* ``{"generate": "demos"}`` -- the shipped demo catalogue, itself populated
  from the ``.cml`` scripts' headers;
* ``{"generate": "presets"}`` -- ``ui/data/presets.json``, whose titles and
  tooltips are the ones the documentation quotes;
* ``{"generate": "tours"}`` -- ``plugins/demos/tours/*.json``.

And ``{"include": "<name>"}`` splices one named menu into another's
children, which is how Build and Wizard live under Tools without a second
copy of either.

What stays enforced (by ``test_menu_bar``, not by trust): every command on
the bar is a registered chimol command, every ``set``/``unset`` names a real
setting, and the bar keeps PyMOL's names and order.

Why this is engine code
-----------------------
Every host's painted chrome reads these tables. The data is engine; the builders
come to it.
"""

from __future__ import annotations

import json
import pathlib
from typing import Any, Callable

from chimol.i18n import mark

from .objects import SEP, MenuEntry


#: The config this module loads. Beside the other gui/ specs it configures.
MENUS_JSON = pathlib.Path(__file__).resolve().parents[1] / "data" / "menus.json"


def _load_config() -> dict[str, Any]:
    """Read the menu config, refusing to run on a broken one.

    A missing or unparseable menu file is a broken build, not a degraded
    mode: a viewer that silently starts without its menus sends whoever hit
    it hunting a code bug when the answer is one JSON error away. Raised at
    import, where every test run sees it.
    """
    try:
        with open(MENUS_JSON, encoding="utf-8") as handle:
            config = json.load(handle)
    except OSError as exc:
        raise RuntimeError(f"chimol: cannot read the menu config {MENUS_JSON}: {exc}") from exc
    except ValueError as exc:
        raise RuntimeError(f"chimol: the menu config {MENUS_JSON} is not valid JSON: {exc}") from exc
    if not isinstance(config.get("menus"), dict) or not config.get("menu_bar"):
        raise RuntimeError(
            f"chimol: the menu config {MENUS_JSON} has no 'menus'/'menu_bar'"
        )
    return config


#: The generated sections, by name: ``fn() -> tuple[MenuEntry, ...]``. The
#: three shipped ones register below; a plugin adds its own through
#: ``PluginAPI.add_menu_generator`` and names it in a ``{"generate": ...}``
#: row of a menu it contributes (or, for the shipped menus, in menus.json).
_GENERATORS: dict[str, tuple[Callable[[], tuple], str]] = {}
_REVISION = [0]   # bumped by every registration/contribution: menu_bar() rebuilds on change

#: Sections a menu asked for and nothing provided, for whoever wants to check
#: (a test, `doctor`). Not an error at build time -- see :func:`_generator`.
_MISSING_GENERATORS: set[str] = set()


def register_generator(name: str, fn: Callable[[], tuple], *, owner: str = "core") -> bool:
    """Register a generated section under *name*. First owner keeps a name."""
    if name in _GENERATORS:
        return False
    _GENERATORS[name] = (fn, owner)
    _REVISION[0] += 1
    return True


def unregister_generators(owner: str) -> None:
    for name in [n for n, (_f, o) in _GENERATORS.items() if o == owner]:
        del _GENERATORS[name]
    _REVISION[0] += 1


def _generator(name: str, where: str) -> tuple[MenuEntry, ...]:
    """Build one of the generated sections -- data that lives elsewhere.

    A section nobody registered is **empty**, not fatal. It used to raise, and
    that was right while every generator shipped in the core: the only way to
    ask for one that did not exist was to misspell it in `menus.json`.

    Now the sections belong to the features that own the data -- the presets
    plugin generates the Preset menu, the demos plugin the Demo menu -- and a
    plugin can be absent, because a user switched it off or a build left it
    out. A menu bar that refuses to draw at all because one of its sections has
    no provider is a viewer that will not start over a missing feature.

    The name is still checked, once every plugin has loaded; see
    `test_menus_json.py`.
    """
    entry = _GENERATORS.get(name)
    if entry is None:
        _MISSING_GENERATORS.add(name)
        return ()
    return tuple(entry[0]())


def _rows(spec: dict[str, Any], where: str, menus: dict[str, Any]) -> tuple[MenuEntry, ...]:
    """One config row as the entries it stands for -- one for a plain entry,
    **many** for the two splicing forms.

    ``{"include": "<menu>"}`` splices that menu's rows into whatever list the
    row sits in, which is how Build and Wizard live under Tools without a
    second copy of either; ``{"generate": "<section>"}`` splices a section
    built from data that lives somewhere better (the demo catalogue, the
    presets file, the tours directory). Both are *row-level* rather than
    wrapping entries: a wrapper would draw as a submenu one level deeper
    than the config reads.
    """
    if spec.get("separator"):
        return (SEP,)
    include = spec.get("include")
    if include:
        if include not in menus:
            raise RuntimeError(
                f"chimol: {where} includes menu {include!r}, which the config "
                "does not define"
            )
        return _menu(str(include), menus)
    generate = spec.get("generate")
    if generate:
        return _generator(str(generate), where)
    prompt = spec.get("prompt")
    file_prompt = spec.get("file_prompt")
    label = str(spec.get("label", ""))
    return (
        MenuEntry(
            label,
            spec.get("command") or None,
            str(spec.get("note", "") or ""),
            prompt=tuple(str(p) for p in prompt) if prompt else None,
            file_prompt=tuple(str(f) for f in file_prompt) if file_prompt else None,
            children=tuple(
                child
                for row in spec.get("children", ())
                for child in _rows(
                    row, f"{where}/{label or '?'}", menus
                )
            ),
            color=str(spec["color"]) if spec.get("color") else None,
        ),
    )


def _menu(name: str, menus: dict[str, Any]) -> tuple[MenuEntry, ...]:
    """One named menu from the config."""
    if name not in menus:
        raise RuntimeError(f"chimol: the menu config does not define {name!r}")
    return tuple(
        entry
        for row in menus[name]
        for entry in _rows(row, name, menus)
    )


# --------------------------------------------------------------------------- #
# The generated sections -- data that already lives somewhere better
# --------------------------------------------------------------------------- #
def _demo_menu() -> tuple[MenuEntry, ...]:
    """The shipped demos, built from the one table that lists them.

    Generated rather than transcribed: a demo added to `DEMOS` and forgotten
    here would be shipped and unreachable.
    """
    from ...plugins.demos.catalog import DEMOS, LEFT_OUT_NOTE, available_demos

    offered = available_demos()
    petworld_keys = {
        "flagellarmotor", "hiv", "postsynmushroom", "postsynstubby", "presynapse",
        "sarscov2", "syngap", "synvesicle", "t7phage", "t7phageentry",
    }
    standard = []
    petworld = []
    for key, title, note in offered:
        entry = MenuEntry(title, f"demo {key}", note)
        if key in petworld_keys or "petworld" in note.lower() or "yasara" in note.lower():
            petworld.append(entry)
        else:
            standard.append(entry)

    entries = list(standard)
    if petworld:
        entries.append(
            MenuEntry(mark("PetWorld Gigastructures"), None, mark("Extreme-scale biomolecular models (YASARA)"), children=tuple(petworld))
        )

    if len(offered) < len(DEMOS):
        entries.append(MenuEntry(LEFT_OUT_NOTE, None))

    # The tours are **not** here. They live under Help: a demo runs itself and
    # shows a finished result, and a tour points at the controls and waits for
    # you to press them, which is the same kind of thing as the command list.
    entries.append(SEP)
    entries.append(
        MenuEntry(mark("List them at the prompt"), "demo",
                  mark("List every demo in the info panel; a click runs it."))
    )
    entries.append(
        MenuEntry(mark("Edit a demo script\u2026"), "demo_edit",
                  mark("A demo is a starting point, not a fixed recital."))
    )
    entries.append(MenuEntry(mark("New script\u2026"), "demo_edit new"))
    return tuple(entries)




def _tour_entries() -> tuple[MenuEntry, ...]:
    """The guided tours, as one submenu of Help.

    In a **submenu** rather than as rows, because there will be more of them:
    one per workflow worth teaching, each with a sentence of a title. Loose
    in Help they would push Reset GUI and Debug Mode off the bottom of the
    list within a handful of additions.
    """
    from ..tours import available_tours

    tours = available_tours()
    if not tours:
        return ()
    return (
        MenuEntry(mark("Tours"), None,
                  mark("Step by step through a workflow, pointing at the real "
                  "controls and waiting for you to press them."),
                  children=tuple(
                      MenuEntry(title, f"tour {key}",
                                mark("Points at each control and waits for you."))
                      for key, title in tours
                  )),
    )


# The Preset menu is generated by the presets *plugin* (it owns the recipes
# and the file that declares them), through the same `add_menu_generator`
# a third party uses. It was built here, by importing that module -- which
# is the core reaching into a feature, and became an import cycle the day
# the feature became a plugin.
register_generator("demos", _demo_menu, owner="core")
register_generator("tours", _tour_entries, owner="core")

_CONFIG = _load_config()
_MENUS = _CONFIG["menus"]

#: Menus PyMOL has that chimol cannot fill at all, and why.
OMITTED_MENUS: dict[str, str] = {
    str(name): str(reason)
    for name, reason in (_CONFIG.get("omitted_menus") or {}).items()
}

#: Menus chimol adds that PyMOL's bar does not have. Kept in one place so the
#: ordering test can hold PyMOL's menus to PyMOL's order while allowing these.
EXTRA_MENUS: frozenset[str] = frozenset(
    str(name) for name in (_CONFIG.get("extra_menus") or ())
)

#: PyMOL menus chimol keeps but does not give a place on the bar, and where
#: they went. Different from :data:`OMITTED_MENUS`, which is what chimol cannot
#: fill: everything here is still built, still complete, and reachable one
#: level down.
FOLDED_MENUS: dict[str, str] = {
    str(name): str(where)
    for name, where in (_CONFIG.get("folded_menus") or {}).items()
}

#: chimol's own menus that are submenus rather than bar entries.
NESTED_MENUS: dict[str, str] = {
    str(name): str(where)
    for name, where in (_CONFIG.get("nested_menus") or {}).items()
}

#: The bar's menus, by the name each is spelled with. Read through the module
#: attribute of the same name -- ``bar.DISPLAY_MENU`` -- which **builds it when
#: asked** rather than when this module is imported.
#:
#: They were built at import, which meant they were the menus of a chimol with
#: no features in it: a section a plugin generates (Display's Preset submenu is
#: the presets plugin's, Demo is the demos plugin's) could never appear in one,
#: because a module is imported long before anything boots. Anything reading
#: them saw the pre-plugin menus for the life of the process, and there was no
#: symptom -- just a menu missing a section.
_BAR_MENUS: tuple[str, ...] = (
    "File", "Edit", "Build", "Display", "Setting", "Demo", "Tools", "Wizard",
    "Help",
)


def __getattr__(name: str) -> tuple[MenuEntry, ...]:
    """Build ``<NAME>_MENU`` on access, from what is registered *now*."""
    if name == "PRESET_MENU":
        return next(
            (entry.children for entry in __getattr__("DISPLAY_MENU")
             if entry.label == "Preset"),
            (),
        )
    if name.endswith("_MENU"):
        title = name[: -len("_MENU")].title()
        if title in _BAR_MENUS:
            return _menu(title, _MENUS)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

#: The toolbar above the scene: ``(label, command, note)`` triples, every
#: button a command so each press is echoed at the prompt like a typed one.
TOOLBAR: tuple[tuple[str, str, str], ...] = tuple(
    (
        str(row.get("label", "")),
        str(row.get("command", "")),
        str(row.get("note", "") or ""),
    )
    for row in (_CONFIG.get("toolbar") or [])
)

#: The bar, in PyMOL's order, minus the omitted menus, plus chimol's own
#: extras slotted where they read best.
MENU_BAR: tuple[tuple[str, tuple[MenuEntry, ...]], ...] = tuple(
    (str(name), _menu(str(name), _MENUS))
    for name in _CONFIG["menu_bar"]
)


# --------------------------------------------------------------------------- #
# Plugin contributions
# --------------------------------------------------------------------------- #
#: ``(menu title, entries, owner)`` added at run time through
#: ``PluginAPI.add_menu``. :data:`MENU_BAR` is the shipped bar; :func:`menu_bar`
#: is the bar every host installs -- shipped plus contributed. Contributions
#: are keyed by ``(menu, label)`` so a plugin registered on a second viewer
#: does not double its rows.
_CONTRIBUTIONS: list[tuple[str, tuple[MenuEntry, ...], str]] = []

#: A contribution to ``"object:<title>"`` goes to the per-object menu of that
#: title (``object:Action`` -- the A button of every object row), not to the bar.
OBJECT_MENU_PREFIX = "object:"


def contribute(menu: str, entries, *, owner: str = "plugin") -> None:
    """Append *entries* to the menu titled *menu* (created at the end of the bar if new).

    An entry may be a ``MenuEntry`` or a ``{"generate": "<name>"}`` row, which
    splices a registered generator's section in when the bar is built.
    """
    rows = tuple(entries)
    have = {getattr(e, "label", None) for m, es, _ in _CONTRIBUTIONS if m == menu for e in es}
    fresh = tuple(e for e in rows if isinstance(e, dict) or e.label not in have)
    if fresh:
        _CONTRIBUTIONS.append((str(menu), fresh, owner))
        _REVISION[0] += 1


def retract(owner: str) -> None:
    """Remove every contribution *owner* made."""
    _CONTRIBUTIONS[:] = [c for c in _CONTRIBUTIONS if c[2] != owner]
    _REVISION[0] += 1


_BAR_CACHE: dict = {"revision": -1, "bar": None}


def menu_bar() -> tuple[tuple[str, tuple[MenuEntry, ...]], ...]:
    """The bar with the plugins' rows and generators merged in: what a host installs.

    Rebuilt when a generator or a contribution changed since last asked;
    :data:`MENU_BAR` stays the shipped bar as read at import.
    """
    if _BAR_CACHE["revision"] == _REVISION[0] and _BAR_CACHE["bar"] is not None:
        return _BAR_CACHE["bar"]
    shipped = tuple((str(name), _menu(str(name), _MENUS)) for name in _CONFIG["menu_bar"])
    bar = [(title, list(entries)) for title, entries in shipped]
    for menu, entries, _owner in _CONTRIBUTIONS:
        if menu.startswith(OBJECT_MENU_PREFIX):
            continue
        entries = tuple(
            row for e in entries
            for row in (_generator(str(e["generate"]), menu) if isinstance(e, dict) else (e,))
        )
        for title, rows in bar:
            if title == menu:
                rows.extend(entries)
                break
        else:
            bar.append((menu, list(entries)))
    result = tuple((title, tuple(rows)) for title, rows in bar)
    _BAR_CACHE["revision"] = _REVISION[0]
    _BAR_CACHE["bar"] = result
    return result


def object_menu_contributions(title: str) -> tuple[MenuEntry, ...]:
    """The rows plugins added to the per-object menu *title* (``add_menu("object:Action", ...)``)."""
    menu = OBJECT_MENU_PREFIX + str(title)
    return tuple(
        e for m, entries, _owner in _CONTRIBUTIONS if m == menu
        for e in entries if not isinstance(e, dict)
    )
