"""The chrome's image atlas and the image blit end to end.

`emtk.painter.Painter.image` finally has a shipping implementation:
``QuadPainter.image`` (proved in emtk's own suite) resolves through the
host's atlas, and chimol's :mod:`chimol.render.chrome_images` is that atlas.
The UV encoding (negative ``u``) is what lets image quads share one pipeline
and one draw call with glyphs -- asserted here at the pixel level, per the
house rule: a blit through the real renderer must put the image's colours on
the screen, not just move model state.
"""
from __future__ import annotations

import numpy as np
import pytest

from chimol.render.chrome_images import ChromeImage, ChromeImageAtlas

wgpu = pytest.importorskip("wgpu")


def _pattern(w=8, h=8):
    """An RGBA pattern with distinct quadrants."""
    px = np.zeros((h, w, 4), np.uint8)
    px[: h // 2, : w // 2] = (255, 0, 0, 255)
    px[: h // 2, w // 2:] = (0, 255, 0, 255)
    px[h // 2:, : w // 2] = (0, 0, 255, 255)
    px[h // 2:, w // 2:] = (255, 255, 0, 255)
    return px


def test_place_encodes_negative_u_and_returns_a_region():
    atlas = ChromeImageAtlas(width=64, height=64)
    region = atlas.place(ChromeImage("a", _pattern(8, 8)))
    assert region is not None
    (u0, v0), (u1, v1) = region
    # u negative-encoded: -(1 + texel/width), v plain texels; half a texel inside the image
    assert u0 == pytest.approx(-(1 + 0.5 / 64))
    assert u1 == pytest.approx(-(1 + 7.5 / 64))
    assert (v0, v1) == (0.5, 7.5)
    # u grows more negative with texel position (the decode is
    # `-(u) - 1`), and the whole range sits below the -0.5 discriminator.
    assert u1 < u0 and u0 < -0.5 and u1 < -0.5


def test_pixels_land_premultiplied_and_dirty_once():
    atlas = ChromeImageAtlas(width=64, height=64)
    half = np.zeros((4, 4, 4), np.uint8)
    half[..., 0] = 255                     # red at 50% alpha
    half[..., 3] = 128
    atlas.place(ChromeImage("k", half))
    dirty, v1 = atlas.dirty_since(0)
    assert len(dirty) == 1 and v1 == 1
    x, y, w, h = dirty[0]
    assert atlas.pixels[y, x, 0] == pytest.approx(255 * 128 / 255, abs=1)
    # unchanged content: no write, no version bump
    atlas.place(ChromeImage("k", half))
    dirty, v2 = atlas.dirty_since(v1)
    assert dirty == [] and v2 == v1
    # changed content: the same region rewrites (no growth)
    atlas.place(ChromeImage("k", _pattern(4, 4)))
    dirty, v3 = atlas.dirty_since(v1)
    assert len(dirty) == 1 and v3 > v1
    assert len(atlas._placed) == 1


def test_the_atlas_grows_for_a_large_image_and_declines_what_is_none():
    atlas = ChromeImageAtlas(width=16, height=16)
    assert atlas.place(ChromeImage("big", _pattern(32, 32))) is not None
    assert (atlas.width, atlas.height) == (32, 32)
    assert atlas.place(object()) is None


def test_the_letters_of_a_theme_with_a_system_font_find_a_place():
    from emtk import theme
    from emtk.quad_painter import QuadPainter

    before = theme.current_theme()
    theme.apply_theme("dark")
    try:
        atlas = ChromeImageAtlas()
        painter = QuadPainter(scale=2.0)
        painter.image_uv_resolver = atlas.place
        painter.text(0.0, 0.0, 100.0, 20.0, 0, "Load example", (230, 230, 230))
        assert len(painter.drawn_images) == len("Loadexample")
        assert all(atlas.place(letter) is not None for letter in painter.drawn_images)
    finally:
        theme.apply_theme(before)


def test_blocks_made_before_the_atlas_grew_are_made_again():
    """The vertices of a frame that is kept must not point where another image lies now."""
    from emtk.gpu_atlas import image_texel
    from emtk.quad_painter import QuadPainter
    from emtk.redraw import BlockCache

    atlas, cache = ChromeImageAtlas(width=16, height=16), BlockCache()

    def emit(name, size):
        painter = QuadPainter()
        painter.image_uv_resolver = atlas.place
        painter.image(0.0, 0.0, 8.0, 8.0, ChromeImage(name, _pattern(size, size)))
        return painter.vertices(), painter.drawn_images

    moves = -1
    while moves != atlas.moves:
        moves = atlas.moves
        built = cache.build(((moves, n), lambda n=n, s=s: emit(n, s)) for n, s in (("a", 8), ("b", 32)))
    u = min(built[0][0][:, 2], key=abs)
    region = atlas.place(ChromeImage("a", _pattern(8, 8)))
    assert u == pytest.approx(region[0][0]) and image_texel(u, atlas.width) >= 0.0


def test_the_blit_reaches_the_frame_pixels(tmp_path):
    """The end-to-end gate: image quads through the real chrome draw."""
    from emtk.quad_painter import QuadPainter

    from chimol.render.chrome_images import image_atlas
    from chimol.render.wgpu_backend import WgpuMeshRenderer

    try:
        renderer = WgpuMeshRenderer(64, 64)
    except Exception as exc:                 # pragma: no cover - no adapter
        pytest.skip(f"no GPU adapter: {exc}")

    atlas = image_atlas()
    painter = QuadPainter()
    painter.image_uv_resolver = atlas.place
    # A 32x32 image across the middle of a 64x64 frame
    painter.image(16.0, 16.0, 32.0, 32.0, ChromeImage("probe", _pattern()))
    # A solid frame around it, so the empty rest of the frame is not black
    painter.fill_rect(0.0, 0.0, 64.0, 64.0, (0, 0, 0, 0))
    vertices = painter.vertices()
    assert vertices is not None and len(vertices)

    from chimol.core.camera.view_state import unpack_view_state
    from chimol.render import pack, scene

    empty = pack.pack_scene(scene.Scene(objects=[], center=(0.0, 0.0, 0.0),
                                        radius=1.0))
    state = [1, 0, 0, 0, 1, 0, 0, 0, 1, 0.0, 0.0, -10.0, 0.0, 0.0, 0.0,
             0.1, 100.0, 45.0]
    unpack_view_state(state)
    img = renderer.render(empty, state, chrome=vertices)

    # The image's quadrants, sampled at their centres (the image spans
    # pixels 16..48; its quadrants at 24/40).
    def px(x, y):
        return img[y, x]

    assert tuple(int(c) for c in px(24, 24)) == (255, 0, 0)
    assert tuple(int(c) for c in px(40, 24)) == (0, 255, 0)
    assert tuple(int(c) for c in px(24, 40)) == (0, 0, 255)
    assert tuple(int(c) for c in px(40, 40)) == (255, 255, 0)
    # outside the image: the background shows
    assert int(px(5, 5)[0]) < 8
