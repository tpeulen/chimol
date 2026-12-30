"""``Cmd``: the command object every host drives.

Assembled from a **list** of command groups rather than written as one
eighteen-base class, so the list can be read (and tested), shortened for a
smaller host, or extended -- and so that plugins add their groups at run
time through :meth:`BaseCmd.register_group` instead of by editing this file.
The order is load-bearing: the registry keeps the *first* owner of a name,
so ``LoaderCommands`` outranks everything, exactly as the mixin MRO did.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from .builtin.animation import AnimationMixin
from .base import BaseCmd
from .builtin.editing import EditingMixin
from .builtin.figure import FigureMixin
from .builtin.wizards import WizardMixin
from .builtin.lifecycle import LifecycleMixin
from .builtin.loader import LoaderCommands
from .builtin.measurements import MeasurementMixin
from .builtin.rendering import RenderingMixin
from .builtin.selection import SelectionMixin
from .builtin.session import SessionMixin
from .builtin.settings import SettingsMixin
from .builtin.convert import ConvertMixin
from .builtin.surface_coloring import SurfaceColoringMixin
from .builtin.camera_modes import CameraModesMixin
from .builtin.volumes import VolumeMixin

if TYPE_CHECKING:  # pragma: no cover
    from ..hosts.base import ViewerHost

MixinType = type[BaseCmd]

#: The core command groups, in registry priority order (first wins a name).
#: Labelling and symmetry are not here: they are plugins now
#: (``chimol.plugins.labelling``, ``chimol.plugins.symmetry``) and register
#: through the same API a third-party plugin uses.
DEFAULT_GROUPS: tuple[MixinType, ...] = (
    LoaderCommands, SelectionMixin, SettingsMixin, RenderingMixin,
    AnimationMixin, MeasurementMixin, WizardMixin, EditingMixin,
    LifecycleMixin, SessionMixin, VolumeMixin, ConvertMixin, FigureMixin,
    SurfaceColoringMixin, CameraModesMixin,
)


def compose(groups: tuple[MixinType, ...] = DEFAULT_GROUPS, name: str = "Cmd") -> type:
    """Build a ``Cmd`` class from *groups* (mixins) over :class:`BaseCmd`.

    The class loads the plugins (``chimol.plugins.load_plugins``) at the end
    of ``__init__`` unless ``plugins=False`` -- a test that wants a bare
    command object, or a plugin list of its own, passes that and calls
    :func:`~chimol.plugins.load_plugins` itself.
    """

    def as_(self, rep: str) -> None:
        """Expose the ``as`` command under a valid Python name (``as`` is a keyword)."""
        self.show_as(rep)

    def __init__(self, window: "ViewerHost | None" = None, *, plugins: bool = True) -> None:
        BaseCmd.__init__(self, window)
        self.plugins = None
        #: What this object's boot did, stage by stage; `doctor` prints it.
        self.boot = None
        if plugins:
            # The `plugins` stage of the boot (`chimol.boot`), rather than a
            # bare `load_plugins`: it is where the dependency order is applied
            # and where the record a `doctor` prints comes from. The stages
            # around it -- settings, chrome, host -- belong to whoever is
            # assembling the application.
            from ..boot import BootRecord, boot_plugins  # noqa: PLC0415

            self.boot = BootRecord()
            boot_plugins(self, self.boot)

    return type(name, (*groups, BaseCmd), {
        "as_": as_,
        "__init__": __init__,
        "__doc__": "The command object: the core groups plus every loaded plugin's.",
        "__module__": __name__,
    })


Cmd = compose()

__all__ = ["Cmd", "DEFAULT_GROUPS", "compose"]
