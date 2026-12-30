"""The Preset menu, generated from the file that declares the presets.

Registered by the plugin through `PluginAPI.add_menu_generator`, which is what
a third-party plugin uses for the same job. The core menu builder used to build
this section itself by importing `load_reference_presets` -- so the menu knew a
feature's module, and the day that feature became a plugin the import closed a
cycle (`plugins.api` -> `ui.wizards` -> `ui.menus.bar` -> `plugins.presets`).
"""

from __future__ import annotations

from chimol.i18n import mark

from ...ui.menus.objects import SEP, MenuEntry
from .commands import load_reference_presets


def preset_menu() -> tuple[MenuEntry, ...]:
    """The reference viewer's presets, generated from the JSON that declares them.

    Title *and* tooltip come from `ui/data/presets.json`, which is also what
    `preset_cx` lists and what the documentation quotes. A menu label written
    anywhere else would be a second copy of a sentence that already exists,
    and the second copy is the one that goes stale.
    """
    entries = [
        MenuEntry(entry["title"], f"preset_cx {key}", entry["description"])
        for key, entry in load_reference_presets().items()
    ]
    if not entries:
        return ()
    entries.append(SEP)
    entries.append(
        MenuEntry(mark("List them at the prompt"), "preset_cx",
                  mark("Print every preset and what it does."))
    )
    return tuple(entries)
