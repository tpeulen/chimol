"""``Viewer``, and every module-level name the old ``viewer.py`` had (from ``_common``)."""
from . import _common as _c

# The old module's namespace, whole: constants, helpers and the imports
# other modules reached through here (``from ..{stem} import X``).
globals().update({k: v for k, v in vars(_c).items() if not k.startswith("__")})
from .viewer import HeadlessViewer, Viewer  # noqa: E402,F401
