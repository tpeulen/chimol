"""How a chimol comes up: named stages, in order, recorded.

Everything a viewer needs exists before the thing that uses it, and the order
is written down here rather than implied by which constructor happens to run
first. That is not bookkeeping. The chrome asks the plugins for the sections of
its menus; a menu built before the plugins registered theirs is a menu with a
hole in it, and that is exactly what happened the day the Preset menu became
the presets plugin's -- the menu bar was built during the command layer's
construction, the plugin registered its generator a moment later, and the
section was empty until something rebuilt it.

The stages, in order, each depending only on the ones before it:

``settings``
    The display configuration and the logging setup. Nothing else may read a
    setting before this, and everything after it may.
``engine``
    The viewer, its services and the command layer -- the core commands, which
    are the ones a viewer cannot be without.
``plugins``
    Every feature registers, in **dependency order**
    (:func:`chimol.plugins.boot_order`): a plugin that names another in
    ``requires`` is loaded after it. Features are ordinary plugins here --
    presets, exporting, interactions, mutagenesis -- so this stage is where
    most of what a user calls "chimol" arrives.
``chrome``
    The menus, the panels and the keybindings, built from what the previous
    stage registered.
``host``
    The window, the canvas and the event loop. The only stage that knows a
    toolkit.

A stage that fails is recorded and the boot continues. A viewer that will not
start because one feature is broken is worse than a viewer that starts and says
which feature is broken -- and ``doctor`` prints this record.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

__all__ = ["STAGES", "Stage", "BootRecord", "boot_plugins", "current"]

#: The stages, in order, with what each one is for.
STAGES: tuple[tuple[str, str], ...] = (
    ("settings", "the display configuration and logging"),
    ("engine", "the viewer, its services and the core commands"),
    ("plugins", "every feature registers, in dependency order"),
    ("chrome", "menus, panels and keybindings, from what registered"),
    ("host", "the window, the canvas and the event loop"),
)


@dataclass
class Stage:
    """One stage of a boot: what it was, how long it took, what it said."""

    name: str
    ms: float = 0.0
    detail: str = ""
    error: str = ""

    def __str__(self) -> str:
        state = f"failed: {self.error}" if self.error else (self.detail or "ok")
        return f"{self.name:<9} {self.ms:6.1f} ms  {state}"


@dataclass
class BootRecord:
    """What happened, stage by stage. Printed by ``doctor``."""

    stages: list[Stage] = field(default_factory=list)

    def add(self, name: str, run: Callable[[], str]) -> Stage:
        """Run one stage, time it, and keep what it reported.

        An exception is *recorded*, not raised: the stages after it still run,
        so a viewer with a broken feature starts and can be asked what broke.
        """
        started = time.perf_counter()
        stage = Stage(name=name)
        try:
            stage.detail = run() or ""
        except Exception as exc:  # noqa: BLE001 - a stage may fail; the boot goes on
            stage.error = f"{type(exc).__name__}: {exc}"
        stage.ms = (time.perf_counter() - started) * 1000.0
        self.stages.append(stage)
        return stage

    @property
    def failed(self) -> list[Stage]:
        """The stages that raised."""
        return [s for s in self.stages if s.error]

    @property
    def ms(self) -> float:
        """How long the whole boot took."""
        return sum(s.ms for s in self.stages)

    def report(self) -> list[str]:
        """The record as lines, in boot order."""
        lines = [str(stage) for stage in self.stages]
        lines.append(f"{'total':<9} {self.ms:6.1f} ms")
        return lines


#: The most recent boot, for ``doctor``. One viewer per process is the normal
#: case; a second overwrites it, which is what "most recent" means.
_LAST: BootRecord | None = None


def current() -> BootRecord | None:
    """The most recent :class:`BootRecord`, or ``None`` before anything booted."""
    return _LAST


def boot_plugins(cmd: Any, record: BootRecord | None = None) -> Any:
    """Run the ``plugins`` stage on *cmd* and return what loaded.

    Split out because the command layer boots this much of itself: a ``Cmd``
    without its features is not a chimol, and every host builds one. The stages
    around it belong to whoever is assembling the application -- the settings
    are already read by the time anything imports a viewer, and the chrome and
    the host are the caller's.
    """
    global _LAST

    record = record if record is not None else BootRecord()
    _LAST = record

    def run() -> str:
        from .plugins import load_plugins  # noqa: PLC0415 - plugins import commands

        loaded = load_plugins(cmd)
        cmd.plugins = loaded
        names = ", ".join(sorted(loaded.names()))
        if loaded.failed:
            broken = ", ".join(sorted(loaded.failed))
            return f"{len(loaded.loaded)} loaded ({names}); failed: {broken}"
        return f"{len(loaded.loaded)} loaded ({names})"

    record.add("plugins", run)
    return getattr(cmd, "plugins", None)
