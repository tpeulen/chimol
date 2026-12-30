"""Separate engine module namespaces inside a shared notebook interpreter.

Pyodide, NumPy and the resolved GPU backend are shared. The engine and widget
modules retain their own settings, registries and queues, so no caller has to
know which module-level mutable objects the next plugin might introduce.
Calls run serially on the browser thread; this is isolation, not a sandbox.
"""
from __future__ import annotations

import contextlib
import importlib
import logging
import pathlib
import sys
from collections.abc import Iterator
from typing import Any, cast

_ACTIVE: ModuleNamespace | None = None
_SCALARS = (str, bytes, int, float, bool, type(None))
logger = logging.getLogger(__name__)


class ModuleNamespace:
    """Activate one output's imports only while it executes Python."""

    def __init__(self, root: str, *, enter=None, leave=None,
                 packages=("chimol", "chimol_plugins", "emtk"), shared=("emtk.gpu",)) -> None:
        self.root = str(root)
        self.packages = packages
        self.shared = shared
        self.modules: dict[str, Any] = {}
        self.enter = enter
        self.leave = leave
        self.closed = False
        self.page: Any = None
        self.surface: Any = None

    def owns(self, name: str) -> bool:
        def matches(prefixes):
            return any(name == prefix or name.startswith(prefix + ".") for prefix in prefixes)
        return matches(self.packages) and not matches(self.shared)

    def _take_modules(self) -> dict:
        return {name: sys.modules.pop(name) for name in list(sys.modules) if self.owns(name)}

    @contextlib.contextmanager
    def active(self) -> Iterator[None]:
        global _ACTIVE
        if self.closed:
            raise RuntimeError("This notebook viewer has been disposed")
        if _ACTIVE is self:
            yield
            return
        if _ACTIVE is not None:
            raise RuntimeError("Shared interpreter is busy; use emtkInvoke for asynchronous commands")
        previous = self._take_modules()
        old_path = sys.path[:]
        sys.modules.update(self.modules)
        sys.path.insert(0, self.root)
        _ACTIVE = self
        entered = False
        try:
            if self.enter is not None:
                self.enter()
                entered = True
            yield
        finally:
            self.modules = self._take_modules()
            sys.modules.update(previous)
            sys.path[:] = old_path
            _ACTIVE = None
            if entered and self.leave is not None:
                self.leave()

    def wrap(self, value):
        if isinstance(value, (*_SCALARS, NamespaceProxy)):
            return value
        if callable(value) or self.owns(type(value).__module__) or isinstance(value, (dict, list, tuple)):
            return NamespaceProxy(self, value)
        return value

    def close(self) -> None:
        if self.closed:
            return
        with self.active():
            if self.surface is not None:
                self.surface.close()
                viewer = getattr(self.surface, "view", None)
                if viewer is not None:
                    viewer.playback.pause()
                    viewer.destroyed.emit()
                plugins = getattr(getattr(self.surface, "cmd", None), "plugins", None)
                if plugins is not None:
                    plugins.unload_all()
                renderer = getattr(self.surface, "renderer", None)
                if renderer is not None:
                    device = getattr(renderer, "device", None)
                    seen: set[int] = set()

                    def release(value):
                        if value is device or id(value) in seen:
                            return
                        seen.add(id(value))
                        if isinstance(value, dict):
                            for item in value.values():
                                release(item)
                            return
                        if isinstance(value, (list, tuple, set)):
                            for item in value:
                                release(item)
                            return
                        destroy = getattr(value, "destroy", None)
                        if callable(destroy):
                            try:
                                destroy()
                            except Exception:
                                logger.exception("could not release a notebook GPU resource")
                        elif type(value).__module__.startswith("chimol.render") and hasattr(value, "__dict__"):
                            for item in vars(value).values():
                                release(item)

                    release(vars(renderer))
            dispatch = sys.modules.get("chimol.core.services.compute_dispatch")
            if dispatch is not None:
                dispatch._pending.clear()
                dispatch._ready.clear()
            jobs = sys.modules.get("emtk.jobs")
            worker = getattr(jobs, "_worker", None)
            if worker is not None:
                worker.terminate()
                worker._handler.destroy()
        self.page = None
        self.surface = None
        self.modules.clear()
        self.closed = True


class NamespaceProxy:
    """Keep public page/app/command entrypoints inside their import context."""

    def __init__(self, namespace: ModuleNamespace, target) -> None:
        object.__setattr__(self, "_namespace", namespace)
        object.__setattr__(self, "_target", target)

    def __getattr__(self, name):
        with self._namespace.active():
            return self._namespace.wrap(getattr(self._target, name))

    def __setattr__(self, name, value):
        with self._namespace.active():
            setattr(self._target, name, _unwrap(value))

    def __call__(self, *args, **kwargs):
        with self._namespace.active():
            return self._namespace.wrap(self._target(
                *(_unwrap(value) for value in args),
                **{key: _unwrap(value) for key, value in kwargs.items()},
            ))

    def __getitem__(self, key):
        with self._namespace.active():
            return self._namespace.wrap(self._target[key])

    def __len__(self):
        with self._namespace.active():
            return len(self._target)

    def __iter__(self):
        with self._namespace.active():
            iterator = iter(self._target)
        while True:
            with self._namespace.active():
                try:
                    item = next(iterator)
                except StopIteration:
                    return
                item = self._namespace.wrap(item)
            yield item

    def close(self) -> None:
        self._namespace.close()


def _unwrap(value):
    return value._target if isinstance(value, NamespaceProxy) else value


def mount_shared(canvas, root: str, spec: str, enter=None, leave=None) -> NamespaceProxy:
    """Mount the normal browser page with per-output imports and filesystem."""
    namespace = ModuleNamespace(root, enter=enter, leave=leave)
    try:
        return _mount(namespace, canvas, root, spec)
    except BaseException:
        namespace.close()
        raise


def _mount(namespace, canvas, root, spec):
    with namespace.active():
        # GPU modules are deliberately shared, including their resolved device.
        emtk = cast(Any, importlib.import_module("emtk"))
        emtk.gpu = importlib.import_module("emtk.gpu")
        from chimol.core.settings.dirs import set_settings_dir

        set_settings_dir(pathlib.Path(root) / "settings")
        web = cast(Any, importlib.import_module("emtk.web.page"))
        # The helpers and class constants must agree with the event forwarder.
        drop_dir = str(pathlib.Path(root) / "dropped")
        mount_dir = str(pathlib.Path(root) / "mounted")
        web.DROP_DIR = drop_dir
        web.MOUNT_DIR = mount_dir
        web.WebPage.DROP_DIR = drop_dir
        web.WebPage.MOUNT_DIR = mount_dir
        from emtk.app import load_app

        namespace.surface = load_app(spec)
        page = web.WebPage(canvas, namespace.surface)
        namespace.page = page
    return NamespaceProxy(namespace, page)
