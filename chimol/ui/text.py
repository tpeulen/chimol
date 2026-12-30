"""How wide text is in the two faces of ChiMOL's interface.

The interface is set in the theme's face (:mod:`emtk.fonts`, the ``ui`` role), whose letters have
different widths. What stands in columns -- the sequence strip, the info panel, the command line
and its log -- is set in the ``code`` role, whose letters are all as wide as each other.

The layout has no painter, so it measures here. The answers are the painter's own: a text is as
wide here as :meth:`emtk.quad_painter.QuadPainter.text_width` says when it is drawn.
"""
from __future__ import annotations

from functools import lru_cache

from emtk import fonts
from emtk.font import load_atlas
from emtk.font_render import font_spec
from emtk.font_render import text_width as _spec_width
from emtk.painter import painter_font

__all__ = ["BASE_FONT_PT", "char_width", "code_face", "text_width"]

#: The point size of the interface at scale 1.0, and the size emtk's own letters are baked at.
BASE_FONT_PT: float = 8.0


def _code_font() -> dict:
    return {"family": fonts.role_family("code")}


@lru_cache(maxsize=8)
def _advance(generation: int) -> float:
    """The width of one letter of the ``code`` face at the base size, for these font settings."""
    spec = font_spec(_code_font())
    return load_atlas().advance() if spec.family == "monospace" else _spec_width(spec, "0", 1.0)


@lru_cache(maxsize=8)
def _interface_spec(generation: int):
    """The interface face a painter starts in, for these font settings."""
    return font_spec(None)


def char_width(font_pt: float) -> float:
    """The width of one letter of the ``code`` face at *font_pt* points, in pixels.

    Only for text drawn inside :func:`code_face`; other text is measured with
    :func:`text_width`.
    """
    return _advance(fonts.generation()) * (float(font_pt) / BASE_FONT_PT)


def text_width(text: str, font_pt: float = BASE_FONT_PT) -> float:
    """The width of *text* in the interface face at *font_pt* points, in pixels."""
    scale = float(font_pt) / BASE_FONT_PT
    spec = _interface_spec(fonts.generation())
    if spec.family == "monospace":
        return load_atlas().advance(str(text)) * scale
    return _spec_width(spec, str(text), scale)


def code_face(p):
    """``with code_face(p):`` -- draw the block in the ``code`` face."""
    return painter_font(p, _code_font())
