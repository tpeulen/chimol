"""The plugin system: the API, discovery, and the in-tree plugins.

A plugin extends chimol without editing it: it adds commands, menu rows,
in-viewport panels (see :class:`~chimol.plugins.api.PluginAPI`). Two kinds are
found:

* **built-in** -- the packages under ``chimol/plugins/`` listed in
  :data:`BUILTIN`, in load order. They are ordinary plugins that ship in the
  wheel and in the browser zip, and they use no more than the API a third
  party gets -- which is the proof the API is enough.
* **drop-in** -- a folder (or a single ``.py``) in ``~/.chimol/plugins``
  (the settings directory's ``plugins/``), in any directory named in
  ``CHIMOL_PLUGIN_DIRS``, or copied into ``chimol/plugins/`` itself. No
  installation: it defines ``plugin`` (or a ``Plugin`` class, or a bare
  ``register(api)``), optionally beside a ``manifest.json``. The way ChiSurf's
  plugins work. ``plugins`` at the prompt lists what loaded and from where;
  ``plugins dir`` opens/creates the user folder; ``plugins reload`` re-scans.
* **installed** -- any distribution exposing an entry point in the group
  ``chimol.plugins`` (a :class:`~chimol.plugins.api.Plugin` object or a
  zero-argument factory). Skipped under Emscripten, where there is no
  ``site-packages``; the browser's plugin set is the zip's.

``CHIMOL_PLUGINS`` narrows the set: ``none`` loads nothing, ``a,b`` loads only
those names (built-in or installed). :func:`load_plugins` is called by ``Cmd``
at the end of its ``__init__``; a plugin whose ``register`` raises is logged
and rolled back, never fatal -- a broken plugin must not take the viewer down.
"""
from __future__ import annotations

import importlib
import importlib.util
import json
import logging
import os
import pathlib
import sys
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from .api import Plugin, PluginAPI

if TYPE_CHECKING:  # pragma: no cover
    from ..commands.base import BaseCmd

log = logging.getLogger("chimol.plugins")

ENTRY_POINT_GROUP = "chimol.plugins"

#: The in-tree plugins, as ``module:attribute`` in load order. Order matters
#: only for name clashes (first registration keeps a command name).
BUILTIN: tuple[str, ...] = (
    "chimol.plugins.representations:plugin",
    "chimol.plugins.symmetry:plugin",
    "chimol.plugins.hierarchy:plugin",
    "chimol.plugins.history:plugin",
    "chimol.plugins.density:plugin",
    "chimol.plugins.neurons:plugin",
    "chimol.plugins.dbg:plugin",
    "chimol.plugins.mutagenesis:plugin",
    "chimol.plugins.interactions:plugin",
    "chimol.plugins.exporting:plugin",
    "chimol.plugins.presets:plugin",
    "chimol.plugins.inspect:plugin",
    "chimol.plugins.agent:plugin",
    "chimol.plugins.labelling:plugin",
    "chimol.plugins.scores:plugin",
    "chimol.plugins.annotations:plugin",
    "chimol.plugins.smlm:plugin",
    "chimol.plugins.pseudobonds:plugin",
)


@dataclass
class LoadedPlugin:
    plugin: Any
    api: PluginAPI
    source: str          # "builtin" | "in-tree" | "drop-in" | "entry_point" | "given"
    ref: str = ""        # module:attr, or the drop-in path


@dataclass
class LoadedPlugins:
    """What :func:`load_plugins` returns: the plugins a ``Cmd`` carries."""

    loaded: dict[str, LoadedPlugin] = field(default_factory=dict)
    failed: dict[str, str] = field(default_factory=dict)

    def names(self) -> list[str]:
        return list(self.loaded)

    def __contains__(self, name: str) -> bool:
        return name in self.loaded

    def unload(self, name: str) -> None:
        entry = self.loaded.pop(name, None)
        if entry is not None:
            entry.api.unload()

    def unload_all(self) -> None:
        for name in list(self.loaded):
            self.unload(name)

    def missing(self, panels=None) -> dict[str, list[str]]:
        """What a plugin registered that the registries no longer hold.

        A plugin records every ``add_*`` it made (``api.panels``, ``api.menus``
        and the rest). Comparing that record against the live registries
        answers a question that "the plugin loaded" cannot: *is what it
        registered still there?*

        It can fail to be. The registries are process-wide and the record is
        per load, so anything that replaces or empties a registry after a
        plugin has written into it -- a module reloaded under the running
        viewer, an ``unregister_owner`` from a teardown that should not have
        run -- leaves a viewer whose plugins all "loaded" and whose panels do
        not exist. That is exactly the state behind "dbg: no such panel;
        plugins loaded: dbg, density, ...", and this is how it is named rather
        than guessed at.

        Parameters
        ----------
        panels : PanelRegistry, optional
            The registry to check against. Defaults to the one belonging to
            the command object each plugin was loaded on, which is the only
            one that can be right: registries are per viewer.

        Returns
        -------
        dict
            ``plugin name -> ["panel:dbg", ...]``, empty when everything a
            plugin registered is still registered.
        """
        out: dict[str, list[str]] = {}
        for name, entry in self.loaded.items():
            registry = panels if panels is not None else getattr(entry.api.cmd, "panels", None)
            if registry is None:
                continue
            gone = [f"panel:{key}" for key in getattr(entry.api, "panels", ())
                    if key not in registry.specs]
            if gone:
                out[name] = gone
        return out


def _resolve(ref: str) -> Any:
    module_name, _, attr = ref.partition(":")
    module = importlib.import_module(module_name)
    obj = getattr(module, attr or "plugin")
    return obj() if isinstance(obj, type) or (callable(obj) and not hasattr(obj, "register")) else obj


def discover_builtin() -> list[tuple[str, Any]]:
    """The in-tree plugins: ``(ref, plugin)`` in :data:`BUILTIN` order."""
    return [(ref, _resolve(ref)) for ref in BUILTIN]


def discover_entry_points() -> list[tuple[str, Any]]:
    """Installed plugins from the ``chimol.plugins`` entry-point group."""
    if sys.platform == "emscripten":
        return []
    try:
        from importlib.metadata import entry_points  # noqa: PLC0415
    except ImportError:  # pragma: no cover
        return []
    out = []
    try:
        eps = entry_points(group=ENTRY_POINT_GROUP)
    except TypeError:  # pragma: no cover - py<3.10 API
        eps = entry_points().get(ENTRY_POINT_GROUP, ())
    for ep in eps:
        try:
            obj = ep.load()
            plugin = obj() if callable(obj) and not hasattr(obj, "register") else obj
        except Exception as exc:  # noqa: BLE001 - one bad distribution
            log.warning("chimol plugin %s failed to load: %s", ep.name, exc)
            continue
        out.append((f"{ep.value}", plugin))
    return out


#: Where drop-in plugins live, besides ``chimol/plugins/`` itself: the user's
#: settings directory (``~/.chimol/plugins`` by default) and every directory
#: in ``CHIMOL_PLUGIN_DIRS`` (``os.pathsep``-separated). A plugin is a folder
#: with an ``__init__.py`` (or a single ``.py`` file) that defines ``plugin``
#: -- an object with ``name`` and ``register(api)`` -- or a ``register(api)``
#: function, or a ``Plugin`` class. An optional ``manifest.json`` beside it
#: may carry ``name``, ``description`` and ``disabled``. No installation, no
#: entry point: drop it in and start chimol -- the way ChiSurf's plugins work.
DROPIN_ENV = "CHIMOL_PLUGIN_DIRS"


def plugin_dirs() -> list[pathlib.Path]:
    """The drop-in directories, in search order (env first, then the user dir)."""
    out: list[pathlib.Path] = []
    raw = os.environ.get(DROPIN_ENV, "")
    for part in raw.split(os.pathsep):
        if part.strip():
            out.append(pathlib.Path(part).expanduser())
    try:
        from ..core.settings.dirs import settings_dir  # noqa: PLC0415

        out.append(settings_dir() / "plugins")
    except Exception:  # noqa: BLE001 - no settings dir is no drop-in dir
        pass
    return out


def user_plugin_dir() -> pathlib.Path:
    """The user's drop-in directory (created on demand by ``plugins dir``)."""
    from ..core.settings.dirs import settings_dir  # noqa: PLC0415

    return settings_dir() / "plugins"


def _plugin_from_module(module, name: str):
    """The plugin object a module offers: ``plugin``, ``Plugin`` or ``register``."""
    obj = getattr(module, "plugin", None)
    if obj is not None:
        return obj() if isinstance(obj, type) else obj
    cls = getattr(module, "Plugin", None)
    if isinstance(cls, type):
        return cls()
    fn = getattr(module, "register", None)
    if callable(fn):
        class _FunctionPlugin:  # noqa: D401 - a shim around a bare register()
            def register(self, api):
                fn(api)
        wrapper = _FunctionPlugin()
        wrapper.name = name
        return wrapper
    return None


def _load_dropin(path: pathlib.Path):
    """Import a folder or a ``.py`` file as ``chimol_plugins.<name>`` and return ``(name, plugin)`` or ``None``."""
    if path.is_dir():
        init = path / "__init__.py"
        if not init.exists():
            return None
        name = path.name
        location, search = init, [str(path)]
    elif path.suffix == ".py" and not path.name.startswith("_"):
        name = path.stem
        location, search = path, None
    else:
        return None
    manifest = {}
    mpath = (path if path.is_dir() else path.parent) / "manifest.json"
    if path.is_dir() and mpath.exists():
        try:
            manifest = json.loads(mpath.read_text(encoding="utf-8"))
        except ValueError as exc:
            log.warning("chimol plugin %s: manifest.json is not valid JSON: %s", name, exc)
    if manifest.get("disabled"):
        return None
    modname = f"chimol_plugins.{name}"
    if "chimol_plugins" not in sys.modules:
        import types  # noqa: PLC0415

        pkg = types.ModuleType("chimol_plugins")
        pkg.__path__ = []  # type: ignore[attr-defined]
        sys.modules["chimol_plugins"] = pkg
    spec = importlib.util.spec_from_file_location(modname, location, submodule_search_locations=search)
    if spec is None or spec.loader is None:
        return None
    module = sys.modules.get(modname)
    if module is None:
        module = importlib.util.module_from_spec(spec)
        sys.modules[modname] = module
        try:
            spec.loader.exec_module(module)
        except Exception as exc:  # noqa: BLE001 - one bad drop-in
            sys.modules.pop(modname, None)
            log.warning("chimol plugin %s failed to import: %s", path, exc, exc_info=True)
            return None
    plugin = _plugin_from_module(module, manifest.get("name") or name)
    if plugin is None:
        log.warning("chimol plugin %s: no `plugin`, `Plugin` or `register` found", path)
        return None
    if not getattr(plugin, "name", None):
        try:
            plugin.name = manifest.get("name") or name
        except Exception:  # noqa: BLE001
            pass
    return (str(path), plugin)


def discover_dropins(dirs=None) -> list[tuple[str, Any]]:
    """Drop-in plugins from :func:`plugin_dirs` (or *dirs*): ``(path, plugin)`` in folder order."""
    out = []
    for directory in (dirs if dirs is not None else plugin_dirs()):
        try:
            if not directory.is_dir():
                continue
            children = sorted(directory.iterdir())
        except OSError:
            continue
        for child in children:
            if child.name.startswith((".", "_")) or child.name == "__pycache__":
                continue
            found = _load_dropin(child)
            if found is not None:
                out.append(found)
    return out


def discover_in_tree_extras() -> list[tuple[str, Any]]:
    """Packages under ``chimol/plugins/`` that carry a ``plugin`` but are not in BUILTIN.

    Copying a plugin folder into ``chimol/plugins/`` is the other drop-in.
    """
    here = pathlib.Path(__file__).resolve().parent
    listed = {ref.partition(":")[0].rsplit(".", 1)[-1] for ref in BUILTIN}
    out = []
    for child in sorted(here.iterdir()):
        if not child.is_dir() or child.name in listed or child.name.startswith(("_", ".")):
            continue
        if not (child / "__init__.py").exists():
            continue
        try:
            module = importlib.import_module(f"{__name__}.{child.name}")
        except Exception as exc:  # noqa: BLE001
            log.warning("chimol plugin %s failed to import: %s", child.name, exc)
            continue
        plugin = _plugin_from_module(module, child.name) if hasattr(module, "plugin") or hasattr(module, "Plugin") else None
        if plugin is not None:
            out.append((f"{__name__}.{child.name}:plugin", plugin))
    return out


def _wanted() -> set[str] | None:
    """The names ``CHIMOL_PLUGINS`` allows; ``None`` = all; empty set = none."""
    raw = os.environ.get("CHIMOL_PLUGINS")
    if raw is None:
        return None
    text = raw.strip().lower()
    if text in ("", "all", "*"):
        return None
    if text == "none":
        return set()
    return {part.strip() for part in text.split(",") if part.strip()}


def boot_order(found: list[tuple[str, Any, str]]) -> list[tuple[str, Any, str]]:
    """Order plugins so that everything a plugin ``requires`` loads before it.

    A plugin may use another's published surface -- mutagenesis draws its bump
    marks with :mod:`chimol.plugins.interactions.overlay`, which the `clashes`
    command draws with too -- and says so in ``requires``. Discovery order is
    the order somebody happened to write a list in; this is what the
    dependencies say, which is the only order that always works.

    Stable: within what the dependencies allow, the discovered order is kept,
    so the boot is reproducible and a plugin cannot change where an unrelated
    one lands.

    A **cycle** is a defect in the plugins, not in the boot: the ones in it are
    left in discovery order and named in the log, so the run continues and the
    problem is visible. A requirement that is simply absent is not an error
    here at all -- ``register`` is where a plugin says whether it can work
    without it (``api.available``), and a user is allowed to switch a feature
    off.

    Parameters
    ----------
    found : list of (ref, plugin, source)
        As discovered.

    Returns
    -------
    list of (ref, plugin, source)
        The order to register in.
    """
    by_name: dict[str, tuple[str, Any, str]] = {}
    for entry in found:
        name = getattr(entry[1], "name", None) or entry[0]
        by_name.setdefault(str(name), entry)

    ordered: list[tuple[str, Any, str]] = []
    placed: set[str] = set()
    walking: list[str] = []

    def place(name: str) -> None:
        if name in placed or name not in by_name:
            return
        if name in walking:
            log.warning(
                "chimol plugins: %s is a dependency cycle; loading them in "
                "discovery order", " -> ".join([*walking[walking.index(name):], name]),
            )
            return
        walking.append(name)
        for need in getattr(by_name[name][1], "requires", ()) or ():
            place(str(need))
        walking.pop()
        placed.add(name)
        ordered.append(by_name[name])

    for entry in found:
        place(str(getattr(entry[1], "name", None) or entry[0]))
    return ordered


def load_plugins(cmd: "BaseCmd", plugins: list[Any] | None = None) -> LoadedPlugins:
    """Register every plugin on *cmd*, in dependency order, and return the record.

    *plugins* overrides discovery (a test hands its own list); otherwise the
    built-ins load first, then the entry points, filtered by ``CHIMOL_PLUGINS``,
    and the whole list is put in :func:`boot_order`.
    """
    found: list[tuple[str, Any, str]]
    if plugins is not None:
        found = [(getattr(p, "name", type(p).__name__), p, "given") for p in plugins]
    else:
        found = [(ref, p, "builtin") for ref, p in discover_builtin()]
        found += [(ref, p, "in-tree") for ref, p in discover_in_tree_extras()]
        found += [(ref, p, "drop-in") for ref, p in discover_dropins()]
        found += [(ref, p, "entry_point") for ref, p in discover_entry_points()]
    found = boot_order(found)
    wanted = _wanted()
    result = LoadedPlugins()
    for ref, plugin, source in found:
        name = getattr(plugin, "name", None) or ref
        if wanted is not None and name not in wanted:
            continue
        if name in result.loaded:
            log.warning("chimol plugin %r registered twice (%s); keeping the first", name, ref)
            continue
        api = PluginAPI(cmd, owner=f"plugin:{name}")
        try:
            plugin.register(api)
        except Exception as exc:  # noqa: BLE001 - never fatal
            log.exception("chimol plugin %r failed to register", name)
            api.unload()
            result.failed[name] = f"{type(exc).__name__}: {exc}"
            continue
        result.loaded[name] = LoadedPlugin(plugin=plugin, api=api, source=source, ref=str(ref))
    return result


__all__ = [
    "BUILTIN", "DROPIN_ENV", "ENTRY_POINT_GROUP", "LoadedPlugin", "LoadedPlugins", "Plugin", "PluginAPI",
    "discover_builtin", "discover_dropins", "discover_entry_points", "discover_in_tree_extras",
    "boot_order", "load_plugins", "plugin_dirs", "user_plugin_dir",
]


def reload_plugins(cmd: "BaseCmd") -> LoadedPlugins:
    """Unload every plugin *cmd* carries, forget the drop-in modules, discover again.

    What ``plugins reload`` does: a plugin folder edited or added under
    ``~/.chimol/plugins`` (or ``CHIMOL_PLUGIN_DIRS``) is picked up without a
    restart. Built-ins re-register too (their modules stay imported).
    """
    current = getattr(cmd, "plugins", None)
    if current is not None:
        for entry in list(current.loaded.values()):
            # Unconditionally, because reload's whole point is that the *new*
            # code takes effect: the shared registries would otherwise keep the
            # old factory whenever a second window still holds the plugin.
            entry.api.release_shared()
        current.unload_all()
    for name in [m for m in sys.modules if m.startswith("chimol_plugins.")]:
        sys.modules.pop(name, None)
    _reimport_builtin_plugins()
    fresh = load_plugins(cmd)
    cmd.plugins = fresh
    return fresh


def _reimport_builtin_plugins() -> list[str]:
    """Re-import the shipped plugin packages, so reload picks up *new code*.

    A drop-in plugin is dropped from ``sys.modules`` above and imported afresh.
    The shipped ones were not: their modules stayed imported, so ``plugins
    reload`` re-registered exactly what was already there. That is fine while a
    reload only means "a folder changed" and wrong the moment chimol itself is
    updated under a running session -- which is how a command added an hour ago
    (``fps_circle``) answered "not implemented" to somebody who had not
    restarted, with a reload that could not help.

    Submodules first, then the package: a plugin's ``register`` imports its
    ``commands`` and ``window`` modules lazily, and reloading the package alone
    leaves those bound to the old ones.

    Returns
    -------
    list of str
        The modules that were re-imported.
    """
    import importlib  # noqa: PLC0415

    prefix = f"{__name__}."
    names = sorted(
        (name for name in list(sys.modules) if name.startswith(prefix)),
        key=lambda name: name.count("."), reverse=True,
    )
    done = []
    for name in names:
        module = sys.modules.get(name)
        if module is None:
            continue
        try:
            importlib.reload(module)
        except Exception:  # noqa: BLE001 - a module that will not reload is not the reload
            log.warning("plugins reload: could not re-import %s", name, exc_info=True)
            continue
        done.append(name)
    return done
