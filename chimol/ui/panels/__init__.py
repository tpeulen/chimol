"""Generic in-viewport panels every host has (settings, forms, the file dialog) and the panel registry.

:mod:`.registry` is how a panel is opened -- by key, through the registry
**the viewer owns** (``cmd.panels``) -- and what a plugin's ``add_panel``
registers into. There is deliberately no module-global one; see that module's
docstring for the reports that came of having had one.
"""
from .registry import (
    OFF_WORDS,
    PanelContext,
    PanelFactory,
    PanelRegistry,
    PanelSpec,
    live_panel,
    register_core,
)

__all__ = ["OFF_WORDS", "PanelContext", "PanelFactory", "PanelRegistry", "PanelSpec",
           "live_panel", "register_core"]
