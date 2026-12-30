"""The chrome's image atlas: where blitted images live.

`emtk.painter.Painter.image` is the optional blit operation; ``QuadPainter``
implements it by asking the host **where** the image lives. This module is
chimol's answer: one atlas for the process, emtk's (:class:`emtk.gpu_atlas.ImageAtlas`), that the
chrome's image quads point into — the same arrangement the glyph atlas gives text, for pictures.

The encoding
------------
An image quad's ``u`` coordinates travel **negative** in the vertex stream:
``u = -(1 + texel_u / atlas_w)``, which lands in ``[-2, -1]``. Glyph and rect
UVs are texel coordinates and therefore always ``>= 0``, so ``u < -0.5`` is a
discriminator the fragment shader can test without a second draw call, a
second pipeline, or one more float in the vertex format — and image quads keep
their place in the chrome's draw order, which a split pass would break (text
drawn after an image must land *on* it: a crosshair over a slice pane).

The singleton
-------------
One atlas per process, like the glyph atlas it sits beside (``load_atlas`` is
the precedent): the canvas installs ``atlas().place`` as the painter's
``image_uv_resolver``, and the renderer flushes the same object's dirty
rectangles each frame. Nothing about it is per-window.

Pixels are stored **premultiplied** — the chrome pipeline composites
premultiplied alpha, and converting on the write keeps the shader a multiply.
"""
from __future__ import annotations

import numpy as np
from emtk.gpu_atlas import ImageAtlas
from emtk.texture import Texture

__all__ = ["ChromeImage", "ChromeImageAtlas", "image_atlas"]


class ChromeImage:
    """A blit's payload: an identity and straight-alpha RGBA8 pixels.

    ``key`` is what the atlas caches the *region* on — the same key with new
    pixels reuses the region and re-uploads; a new key gets a new region.
    Callers that redraw every frame (a slice pane while scrubbing) keep one
    key and hand over fresh arrays.
    """

    __slots__ = ("key", "pixels")

    def __init__(self, key, pixels: np.ndarray) -> None:
        self.key = key
        pixels = np.ascontiguousarray(pixels, dtype=np.uint8)
        if pixels.ndim != 3 or pixels.shape[2] < 4:
            raise ValueError(
                f"ChromeImage wants (h, w, 4) uint8, got {pixels.shape}")
        self.pixels = pixels[:, :, :4]


class ChromeImageAtlas(ImageAtlas):
    """emtk's image atlas, which also takes a :class:`ChromeImage`; ``place`` is the painter's resolver.

    The letters of the interface's face come through here as well (a theme of emtk draws with a
    system font), as :class:`emtk.texture.Texture`. The atlas grows when they need room, and it
    gives the place of an image that is gone to the next one: see :attr:`moves`.
    """

    def __init__(self, width: int = 1024, height: int = 1024, **limits) -> None:
        super().__init__(width, height, **limits)
        #: key of a :class:`ChromeImage` -> the texture that holds its pixels.
        self._textures: dict = {}

    def place(self, handle) -> tuple | None:
        """The place of *handle* as the painter takes it, or ``None`` for what is no image."""
        if isinstance(handle, ChromeImage):
            handle = self._texture(handle)
        return self.region(handle)

    def _texture(self, image: ChromeImage) -> Texture:
        """The texture of *image*'s key, with its pixels; written only when they changed."""
        height, width = image.pixels.shape[:2]
        pixels = image.pixels.tobytes()
        texture = self._textures.get(image.key)
        if texture is None or (texture.width, texture.height) != (width, height):
            texture = self._textures[image.key] = Texture(width, height, pixels)
        elif texture.px != pixels:
            texture.px[:] = pixels
            texture.revision += 1
        return texture


_GLOBAL = None


def image_atlas() -> ChromeImageAtlas:
    """The process-wide atlas (one chrome, one atlas — see the module)."""
    global _GLOBAL
    if _GLOBAL is None:
        _GLOBAL = ChromeImageAtlas()
    return _GLOBAL
