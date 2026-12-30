"""Render a packed scene with WebGPU, from the shared WGSL source.

Why WebGPU
----------
The desktop viewer and a browser viewer have to draw the same picture, and
OpenGL cannot be the common ground: macOS caps it at 4.1 while compute shaders
need 4.3, and WebGL2 has no compute at all. WebGPU is the only API that spans
macOS, Linux/Windows and the browser, so the shader in ``wgsl/`` is compiled here
through wgpu-py and, later, by a browser through the same text.

What this module is
-------------------
The offscreen half: :class:`WgpuMeshRenderer` takes a
:class:`~.pack.PackedScene` and an 18-float PyMOL camera and returns pixels. It
needs no window, which is what makes it directly comparable against the captured
OpenGL baselines -- same commands, same camera, two renderers, two images a human
can put side by side.
"""
from __future__ import annotations

import os
import pathlib
import time
import weakref
from collections import OrderedDict
from typing import Optional, Sequence

import numpy as np

from .depth_cue import fog_planes
from .frame_stats import FrameStats
from .lighting import LightRig, resolve_light_rig
from .pack import PackedScene
from . import chunk_pool, figure, gpu_cull, halo, mesh_cull, oit, postlight, static_batch, temporal, visbuffer
from .nanite import (atoms as nanite_atoms, container as nanite_container, lod as nanite_lod,
                     meshes as nanite_meshes)
from .pipelines import PIPELINES, register_builtin as _register_builtin_pipelines
from ..core.camera.view_state import unpack_view_state

WGSL_DIR = pathlib.Path(__file__).with_name("wgsl")

#: Prepended to every entry-point shader. WGSL has no ``#include``, and the
#: alternative -- one copy of the shading model per pipeline -- is the drift this
#: whole arrangement exists to prevent: a mesh sphere and an impostor sphere have
#: to be indistinguishable where they overlap, which is only true if one function
#: shades both.
WGSL_PRELUDE = "shading.wgsl"

#: The offscreen format the Gaussian field accumulates into. Sixteen-bit float
#: because the sum is unbounded -- a buried atom in a large structure can have a
#: hundred neighbours contributing -- and an 8-bit target saturates at the first
#: few, which shows up as a surface that goes flat in the crowded places and is
#: correct at the edges.
#: The streaming chunk row's stride, named here so the splat pipeline and the
#: container agree without importing the dtype into the hot path.
CHUNK_ROW_BYTES = 12
#: The coarse row's stride: one anisotropic Gaussian per eight children.
CHUNK_GAUSS_ROW_BYTES = 24

_GAUSS_FORMAT = "rgba16float"

#: The companion target: density-weighted view depth, **normalised**.
#:
#: Sixteen-bit float, because `r32float` is not blendable -- wgpu refuses the
#: pipeline outright -- and this target has to be summed like the field beside
#: it. Sixteen bits then requires the normalisation: raw depth is hundreds of
#: scene units and the density is tens, and their product overflows float16's
#: 65,504 on anything bigger than a peptide. The splat therefore writes depth in
#: units of the scene's own radius (`u.gauss.w`), which keeps the sum near the
#: density's own magnitude, and the resolve multiplies it back.
#: The companion target carries **two** density-weighted numbers: the surface
#: depth, and how large the splats reaching this texel are on screen. The
#: second one is what lets the resolve smooth at the scale of the geometry --
#: a gradient taken over a fixed number of texels either weaves (too narrow
#: for the splats) or flattens (too wide for them), and which one it does
#: changes with the zoom.
_GAUSS_DEPTH_FORMAT = "rg16float"


#: The third target: the **surface normal**, density-weighted, accumulated
#: exactly as the colour is.
#:
#: The normal used to be the screen-space gradient of the accumulated depth,
#: and everything wrong with the splat picture came from that one choice: a
#: gradient over a field of overlapping splats is mostly the ripple between
#: them (the herringbone weave), it steps wherever the front-depth claim ends
#: (the rings inside large atoms), and smoothing it enough to hide either
#: takes the shape of the object with it -- flat, blurred, no depth to read.
#: A splat knows its own normal analytically. Averaging *those* is smooth
#: where splats overlap, crisp at a silhouette, and costs no samples at all.
_GAUSS_NORMAL_FORMAT = "rgba16float"


#: Sum, do not blend. Any other blend makes the accumulated field depend on the
#: order the instances happen to be in, so the surface would change when the
#: camera moved.
_ADDITIVE = {
    "color": {"src_factor": "one", "dst_factor": "one", "operation": "add"},
    "alpha": {"src_factor": "one", "dst_factor": "one", "operation": "add"},
}


def _tile_motion(table, ids, was, now, anchor, grid) -> float:
    """How far the chunks moved on screen between two matrices, in tiles.

    The margin an occlusion test needs is a function of how stale its depth
    buffer is. Frame to frame that is a fraction of a tile; across a jump cut
    it is the width of the screen, and the honest answer is then not to use
    the depth at all.
    """
    if not len(ids):
        return 0.0
    centre = np.asarray(table["center"][ids], dtype=np.float64)
    if anchor is not None:
        centre = centre - np.asarray(anchor, dtype=np.float64)
    seen = []
    for matrix in (was, now):
        m = np.asarray(matrix, dtype=np.float64)
        w = centre @ m[3, :3] + m[3, 3]
        ok = w > 1e-9
        xy = (centre @ m[:2, :3].T + m[:2, 3]) / np.where(ok, w, 1.0)[:, None]
        seen.append(np.where(ok[:, None], xy, np.nan))
    shift = np.abs(seen[1] - seen[0])
    if not np.isfinite(shift).any():
        return float("inf")
    rows, columns = grid
    return float(np.nanpercentile(shift, 95)) * 0.5 * max(rows, columns)


def orthographic_projection(proj) -> bool:
    """Whether ``proj`` is orthographic (its w row does not depend on z)."""
    return abs(float(np.asarray(proj)[3, 2])) < 1e-12


def _section_rows(section) -> list:
    """Every plane of ``section`` as ``((nx, ny, nz, d), object_id or None)``.

    A row may carry a fifth element, the id of the one object it cuts
    (PRD-128 WP9, ``slice add, ..., object=<name>``).
    """
    if section is None:
        return []
    rows = list(section)
    if rows and not hasattr(rows[0], "__len__"):
        rows = [rows]
    out = []
    for row in rows:
        row = list(row)
        if len(row) < 4:
            continue
        target = row[4] if len(row) > 4 and row[4] not in (None, "") else None
        out.append((tuple(float(v) for v in row[:4]),
                    None if target is None else str(target)))
    return out


def _section_planes(section) -> list:
    """Normalise ``section`` to a list of ``(nx, ny, nz, d)``: the planes that cut everything.

    One plane or many, and ``None`` for none -- so a caller that only ever has
    a single cut does not have to know that the renderer takes several. A
    plane that names one object (see :func:`_section_rows`) is not among them.
    """
    return [plane for plane, target in _section_rows(section) if target is None]


def _merge_runs_batch(ranges, keep, owner, depth, wanted) -> dict:
    """Every chunk's surviving runs, merged and near-first, in one pass.

    The per-chunk version below is a Python loop over each chunk's slices, and
    at 64 slices across a few hundred chunks that is twenty thousand iterations
    a frame -- 7 ms, once the culling had cut the GPU's share enough for it to
    show. This does the merge with array arithmetic and touches Python once per
    *run*, of which there are a few hundred rather than tens of thousands.

    ``owner`` must be non-decreasing (it is: the batch walks chunks in order).
    """
    out: dict = {}
    index = np.flatnonzero(keep)
    if index.size:
        # A run breaks where the slice index is not consecutive, or where the
        # chunk changes -- two adjacent slices of *different* chunks are not
        # one draw, however adjacent their numbering.
        brk = np.empty(index.size, dtype=bool)
        brk[0] = True
        brk[1:] = (index[1:] != index[:-1] + 1) | (owner[index[1:]] != owner[index[:-1]])
        heads = np.flatnonzero(brk)
        first_slice = index[heads]
        last_slice = index[np.append(heads[1:], index.size) - 1]
        first = ranges[first_slice, 0]
        count = ranges[last_slice, 0] + ranges[last_slice, 1] - first
        near = np.maximum.reduceat(depth[index], heads)
        run_owner = owner[first_slice]

        # Split the runs by chunk, then order each chunk's near-first, so the
        # depth test can reject what is behind rather than shade it.
        cuts = np.flatnonzero(np.diff(run_owner)) + 1
        for group in np.split(np.arange(run_owner.size), cuts):
            if not group.size:
                continue
            order = group[np.argsort(-near[group])]
            out[int(run_owner[group[0]])] = tuple(
                (int(first[k]), int(count[k])) for k in order
            )
    for position in wanted:
        out.setdefault(int(position), ())
    return out


def _merge_runs(ranges, keep, depth=None) -> tuple:
    """Surviving ``(first, count)`` runs, adjacent ones joined, **near first**.

    A chunk's slices are contiguous by construction, so two neighbours that
    both survive are one draw, not two -- which matters because the reason to
    slice at all is fragments, and the reason *not* to is draw calls.

    Merging is done first and the ordering second, because they pull opposite
    ways: joining needs neighbours adjacent, and the depth test needs the
    nearest geometry submitted first so what is behind it can be rejected
    rather than shaded. Morton order is neither -- it is spatial, and along a
    curve that doubles back on the camera repeatedly.
    """
    out: list[list[float]] = []
    for index, ((first, count), ok) in enumerate(zip(ranges, keep)):
        near = -np.inf if depth is None else float(depth[index])
        if not ok:
            continue
        if out and out[-1][0] + out[-1][1] == int(first):
            out[-1][1] += int(count)
            out[-1][2] = max(out[-1][2], near)
        else:
            out.append([int(first), int(count), near])
    if depth is not None:
        out.sort(key=lambda run: -run[2])
    return tuple((int(a), int(b)) for a, b, _ in out)


def load_wgsl(name: str) -> str:
    """Read a shader from the shared ``wgsl`` directory, with the prelude.

    Parameters
    ----------
    name : str
        Entry-point file name, e.g. ``"mesh.wgsl"``. Pass
        :data:`WGSL_PRELUDE` itself to read it alone.

    Returns
    -------
    str
        The prelude followed by the shader, unmodified. Both are shared with the
        browser backend, so nothing may be rewritten on the way through -- a
        per-backend edit here is exactly the drift this arrangement prevents.
        Concatenation is the composition rule, and it is the browser's too.

    Notes
    -----
    A name that is not in :data:`WGSL_DIR` is looked for in **emtk**, which
    is where ``ui.wgsl`` now lives. The chrome's shader belongs to the
    toolkit that emits the quads, not to one consumer of it: chimol and
    emtk's own ``wgpu_host`` compile the same file, so there is nothing to
    keep in step. The prelude is still prepended here -- that is why the
    shader's bindings are group 1 and it leaves group 0 alone.

    The page gets it for free: ``emtk.web.serve`` ships emtk whole, data
    files included, and ``.wgsl`` is one of them.
    """
    path = pathlib.Path(name)
    if path.is_absolute():
        source = path.read_text(encoding="utf-8")
    elif (WGSL_DIR / name).is_file():
        source = (WGSL_DIR / name).read_text(encoding="utf-8")
    else:
        from emtk.wgsl import load_wgsl as _emtk_wgsl

        source = _emtk_wgsl(name)
    if name == WGSL_PRELUDE:
        return source
    return (WGSL_DIR / WGSL_PRELUDE).read_text(encoding="utf-8") + "\n" + source


#: Environment switch for Reversed-Z depth buffer (1.0 -> 0.0).
CHIMOL_REVERSED_Z = os.environ.get("CHIMOL_REVERSED_Z", "1") != "0"


def perspective(fovy_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
    """Perspective projection with WebGPU's 0..1 depth range (Reversed-Z by default).

    OpenGL maps depth to -1..1 and WebGPU to 0..1. Reversed-Z maps near to 1.0 and
    far to 0.0, providing uniform floating-point precision across extreme depth spans.
    """
    t = 1.0 / np.tan(np.radians(max(fovy_deg, 1e-3)) * 0.5)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = t / max(aspect, 1e-6)
    m[1, 1] = t
    m[3, 2] = -1.0
    if CHIMOL_REVERSED_Z:
        if np.isinf(far) or far <= near:
            m[2, 3] = near
        else:
            m[2, 2] = near / (far - near)
            m[2, 3] = (near * far) / (far - near)
    else:
        m[2, 2] = far / (near - far)
        m[2, 3] = near * far / (near - far)
    return m


def orthographic(fovy_deg: float, aspect: float, near: float, far: float,
                 distance: float) -> np.ndarray:
    """Parallel projection, framed to match `perspective` at ``distance``.

    The camera setting is a *projection* switch, not a zoom, so the two have to
    show the same thing at the pivot: the half-height is what the perspective
    frustum spans at the camera's own distance, ``distance * tan(fov/2)``.
    Without that the model jumps in size the moment the box is ticked and the
    setting reads as broken -- which is how PyMOL's does it, and why.

    Same depth convention as :func:`perspective`: WebGPU's 0..1 range, reversed
    so near maps to 1.0 (see :data:`CHIMOL_REVERSED_Z`).
    """
    half = max(abs(float(distance)), 1e-6) * np.tan(
        np.radians(max(fovy_deg, 1e-3)) * 0.5)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = 1.0 / (half * max(aspect, 1e-6))
    m[1, 1] = 1.0 / half
    m[3, 3] = 1.0
    if np.isinf(far) or far <= near:
        # No far plane to normalise against: keep near at 1.0 and let depth
        # fall away linearly, which is what the reversed-Z buffer wants.
        m[2, 2] = -1.0 / max(near, 1e-6)
        m[2, 3] = 1.0
    elif CHIMOL_REVERSED_Z:
        m[2, 2] = 1.0 / (far - near)
        m[2, 3] = far / (far - near)
    else:
        m[2, 2] = -1.0 / (far - near)
        m[2, 3] = -near / (far - near)
    return m


def view_matrix(
    rotation: np.ndarray,
    target: np.ndarray,
    distance: float,
    shift: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """Build the view matrix from PyMOL's rotation, target, distance and shift.

    The camera-space offset is applied **after** the rotation, which slides the
    image without moving the pivot. That separation is the whole of ``origin``:
    it is what lets the molecule rotate about a chosen atom while that atom sits
    off-centre. Dropping it -- which this did until the widget needed picking --
    silently re-centres every view that used ``origin``, and the give-away is
    that a click lands where the molecule *would* be without it.
    """
    r = np.eye(4, dtype=np.float32)
    r[:3, :3] = np.asarray(rotation, dtype=np.float32).reshape(3, 3)
    t = np.eye(4, dtype=np.float32)
    t[:3, 3] = -np.asarray(target, dtype=np.float32).reshape(3)
    back = np.eye(4, dtype=np.float32)
    offset = np.zeros(3) if shift is None else np.asarray(shift, dtype=float).reshape(3)
    back[0, 3] = float(offset[0])
    back[1, 3] = float(offset[1])
    back[2, 3] = float(offset[2]) - float(distance)
    return back @ r @ t



#: Above this many bytes an overlay is compared by a sampled signature rather
#: than by its whole content. Hashing 12.9 MB per frame would cost more than the
#: upload it saves.
_OVERLAY_HASH_LIMIT = 1 << 20

#: Floats per chrome vertex: position, uv, colour, clip box.
#:
#: Mirrors ``ui.wgsl``'s vertex inputs and
#: :data:`emtk.quad_painter.FLOATS_PER_VERTEX`; a mismatch is a
#: stride error, which draws a plausible-looking panel out of the wrong bytes
#: rather than failing.
UI_FLOATS_PER_VERTEX = 12


def _read_atlas_rgba(path) -> np.ndarray:
    """Read the glyph atlas as ``(h, w, 4)`` uint8 RGBA.

    Parameters
    ----------
    path : pathlib.Path
        The atlas PNG.

    Returns
    -------
    numpy.ndarray

    Raises
    ------
    RuntimeError
        If no PNG reader is available. Raised rather than falling back to a
        blank texture, which would draw the whole panel as invisible text and
        look like a layout bug.
    """
    try:
        from PIL import Image
    except Exception as exc:  # pragma: no cover - Pillow is a hard dependency
        raise RuntimeError(f"cannot read the glyph atlas at {path}: {exc}") from exc
    return np.ascontiguousarray(
        np.array(Image.open(path).convert("RGBA"), dtype=np.uint8)
    )

#: How much interleaved vertex data to keep. A quarter-million beads is 8.4 MB,
#: so this holds a large scene and its predecessor without holding every scene
#: anyone has looked at.
_VERTEX_CACHE_BYTES = 256 << 20


def _fast_signature(data: np.ndarray) -> tuple:
    """A cheap stand-in for the content of a large image.

    Parameters
    ----------
    data : numpy.ndarray
        Contiguous uint8 image.

    Returns
    -------
    tuple
        Shape, total, and a strided sample. Enough to notice a repainted panel
        and cheap enough to compute every frame.

    Notes
    -----
    Sampling, not hashing: a full hash of a retina-sized overlay costs more than
    the upload it is meant to avoid. The failure mode is a chrome change this
    misses, which would show as a stale panel for as long as the change lasts --
    so the caller *also* repaints on a timer, and the two together bound the
    staleness without either having to be exact.
    """
    flat = data.reshape(-1)
    return (data.shape, int(flat[::4099].sum()), bytes(flat[::65536][:512]))


def per_device_state(device, kind: str) -> dict:
    """What is built once per device for *kind*, kept on the device object itself.

    Pipelines, layouts and shader modules refer to their device. A table beside
    the devices therefore keeps every device it names alive, a weak-keyed one
    too: its values hold its keys. Each closed window then left its device, its
    pipelines (~90, half a gigabyte with a software adapter) and its polling
    thread behind. On the device, the pair is a cycle nothing else refers to:
    it goes when the last user of the device goes.

    A device that takes no attributes gets a fresh dict (nothing is shared).
    """
    try:
        return device.__dict__.setdefault("_chimol_state", {}).setdefault(kind, {})
    except AttributeError:
        return {}


def drop_device_state(device) -> None:
    """Forget what :func:`per_device_state` keeps on *device*: its owner is closing.

    Not needed for correctness -- the garbage collector frees the cycle -- but
    this frees the pipelines now, not at the next full collection.
    """
    getattr(device, "__dict__", {}).pop("_chimol_state", None)


class WgpuMeshRenderer:
    """Draw the mesh objects of a packed scene, offscreen.

    Parameters
    ----------
    width, height : int
        Framebuffer size in pixels.
    """

    def __init__(
        self,
        width: int = 1280,
        height: int = 860,
        *,
        format: Optional[str] = None,
        device=None,
    ) -> None:
        from emtk.gpu import api as wgpu

        self._wgpu = wgpu
        self.width, self.height = int(width), int(height)
        if device is None:
            from .compute import shared_device

            device = shared_device()
        # A canvas configures its context against a device it already has,
        # and a texture from one device cannot be drawn into by another.
        self.device = device
        # `device.adapter` is a wgpu-py convenience; WebGPU's own API has no
        # such property, so a browser device does not carry one. Diagnostic
        # only -- reaching for it unguarded made the browser backend fail
        # inside the constructor, several layers from anything to do with
        # adapters.
        adapter = getattr(device, "adapter", None)
        self.adapter_info = dict(getattr(adapter, "info", {}) or {})

        # Non-sRGB by default, on purpose. The swap-chain's preferred format is
        # `rgba8unorm-srgb`, which gamma-encodes on write; the OpenGL backend
        # draws to a plain framebuffer and does not. Rendering into an sRGB
        # target here would wash every colour out relative to the baseline -- a
        # clear value of 0.09 comes back as 85 instead of 23 -- and the whole
        # point of the offscreen renderer is to be comparable to that baseline.
        # A window passes whatever format its surface was configured with, and
        # the pipelines are built for it.
        self.format = format or wgpu.TextureFormat.rgba8unorm
        #: Interleaved vertex data, per geometry. A rotating camera redraws the
        #: same geometry sixty times a second, and rebuilding the interleaved
        #: array and re-uploading it was 9 ms of a 21 ms frame on a
        #: quarter-million beads. Keyed on the arrays' identity *and* their
        #: buffer addresses, and holding a reference to the geometry so its
        #: `id` cannot be recycled under the entry.
        self._vertex_cache: "OrderedDict[tuple, tuple]" = OrderedDict()
        #: Per-geometry world bounds, for the off-frustum cull. Computed once
        #: per geometry array (address-keyed, matching the vertex cache) and
        #: reused every frame -- the per-frame cost of culling an object is
        #: then just projecting its eight corners, not touching its vertices.
        #: Holds the geometry weakly: this cache has no limit of its own, and
        #: with a reference it kept every geometry that was ever drawn.
        self._bounds_cache: dict[tuple, tuple] = {}
        #: Mesh compression parameters per cached vertex buffer: signature key
        #: -> ``(anchor, scale)``, so the draw uploads the same anchor/scale the
        #: interleave encoded against.
        self._mesh_encode: dict[tuple, tuple[np.ndarray, float]] = {}
        self._overlay_cache = None
        #: Uniform buffers and bind groups, by draw position. Rewritten each
        #: frame rather than reallocated; see :meth:`_uniform_slot`.
        self._uniform_pool: list = []
        #: The per-frame uniform ring: chunks of
        #: ``UNIFORM_RING_SLOTS`` blocks, each one buffer and one bind group,
        #: a CPU staging copy, and how far this frame has written.
        self._ring_chunks: list = []
        self._ring_cursor = 0

        # PRD-128 WP16: the layouts, shader modules and registry pipelines
        # are the *device's* (per target format), not this renderer's. A
        # second renderer on the same device -- every `grab_image`, every
        # `png`, the benchmark's per-size targets -- used to recompile all
        # of them (26 ms on an M1 Pro before its first frame).
        shared = per_device_state(self.device, f"mesh:{self.format}")
        if "bind_layout" not in shared:
            bind_layout = self.device.create_bind_group_layout(
                entries=[
                    {
                        "binding": 0,
                        "visibility": wgpu.ShaderStage.VERTEX | wgpu.ShaderStage.FRAGMENT,
                        # PRD-128 WP16: every draw's block lives in one ring
                        # buffer, selected by a dynamic offset. A group built
                        # over a buffer of its own is bound with offset 0.
                        "buffer": {"type": wgpu.BufferBindingType.uniform,
                                   "has_dynamic_offset": True},
                    }
                ]
            )
            shared.update(
                # The chrome, the overlay and the upscale bind a block they
                # never read and never take from the ring: a plain layout, so
                # they bind it the way they always did.
                static_bind_layout=self.device.create_bind_group_layout(
                    entries=[{
                        "binding": 0,
                        "visibility": wgpu.ShaderStage.VERTEX | wgpu.ShaderStage.FRAGMENT,
                        "buffer": {"type": wgpu.BufferBindingType.uniform},
                    }]),
                bind_layout=bind_layout,
                pipeline_layout=self.device.create_pipeline_layout(
                    bind_group_layouts=[bind_layout]),
                pipelines={}, shader_modules={}, extra_layouts={},
            )
        self._bind_layout = shared["bind_layout"]
        self._static_bind_layout = shared["static_bind_layout"]
        layout = shared["pipeline_layout"]

        # One pipeline per (geometry kind, depth-write). Opaque geometry writes
        # depth; transparent geometry does not, or the near face of a
        # translucent shell occludes the far face of the same shell and the
        # surface reads solid.
        # Keyed by (kind, mode). ``"opaque"`` writes depth, ``"blend"`` does
        # not, and ``"overlay"`` neither writes nor *tests* it -- an overlay is
        # drawn over the scene whatever is in front of it, which is what makes a
        # selection visible on the far side of a space-filling model.
        # And ``"prepass"``: depth only, no colour -- the first half of a
        # single-layer translucent draw. A translucent mesh drawn twice, depth
        # first and colour second at ``less_equal``, shows its nearest surface
        # and nothing behind it *within the same object*: not its own far
        # side, not the crumbs inside an accessible-volume isosurface. That
        # is `transparency_mode 1`; mode 2 skips the pre-pass and blends every
        # layer in triangle order, which is what made a translucent AV look
        # like a bag of confetti.
        # From the registry (``render/pipelines.py``), and **on demand**:
        # `_pipeline` builds one the first time it is asked for, so a kind a
        # plugin registers after this constructor ran still draws.
        #
        # This used to pre-build every kind in all four modes here -- about
        # fifty pipelines. `create_render_pipeline` returns before the shader
        # is compiled, so that cost did not land in the constructor; it landed
        # on the **first submit**, all of it, whether or not the frame drew any
        # of them. Opening the streaming demo, which draws chunks and nothing
        # else, spent **510 ms** on its first frame compiling meshes, lines,
        # cylinders and markers it never uses. Built on demand it compiles the
        # two or three it actually draws.
        self._pipelines: dict[tuple[str, str], object] = shared["pipelines"]
        self._pipeline_layout = layout
        self._shader_modules: dict[str, object] = shared["shader_modules"]
        self.__dict__["_extra_layouts"] = shared["extra_layouts"]
        for spec in PIPELINES.specs():
            for mode in ("opaque", "blend", "overlay", "prepass"):
                self._pipeline(spec.kind, mode)
        self._overlay_pipeline = None
        self._overlay_layout = None
        #: Fraction of the surface the *scene* is drawn at, in ``(0, 1]``.
        #:
        #: A frame that is fragment-bound -- and an impostor frame at Retina
        #: resolution is exactly that, four times the pixels of the same window
        #: on a 1080p display -- costs what it costs per pixel, not per atom.
        #: So while the camera is moving the scene goes into an offscreen
        #: target this fraction of the surface's linear size and is upscaled
        #: into it; the chrome, the outline and the overlay stay at full size,
        #: because text that is resampled reads as broken rather than as fast.
        #: This is the standard answer (every engine calls it dynamic
        #: resolution) and it is the one lever whose gain is *quadratic*: 0.7
        #: halves the fragments.
        #:
        #: 1.0 skips the offscreen target and its blit entirely, so a still
        #: viewport draws exactly what it drew before this existed.
        self.render_scale = 1.0
        #: PRD-129 G4: the strength of the sharpen pass after a moving or
        #: upscaled TAA resolve, in [0, 1]; set by the hosts from the
        #: `render_mode` preset. 0 (an offscreen `render()`) runs nothing.
        self.sharpen = 0.0
        self._scene_target = None
        #: The screen-space Gaussian surface: two pipelines, a bind-group
        #: layout, a sampler and the offscreen field it accumulates into. Built
        #: on first use -- a scene with no surface never allocates the target.
        self._gauss_pipelines = None
        self._gauss_layout = None
        self._gauss_sampler = None
        self._gauss_target = None
        self._gauss_depth_target = None
        self._gauss_normal_target = None
        self._gauss_front_depth = None
        #: Set by a host per frame: the view is the one of the frame before.
        self.camera_at_rest = False
        self._gauss_target_size = (0, 0)
        #: What the splat field holds (see `_accumulate_gauss`), and how often it could be kept.
        self._field_contents: tuple | None = None
        self._field_pending: tuple | None = None
        self.field_kept = False
        self.fields_kept = 0
        self._silhouette_pipeline = None
        #: The chrome-quad pipeline and the glyph atlas it samples. Built and
        #: uploaded on first use, then kept: the atlas is immutable, and
        #: re-uploading it per frame would put back the cost that drawing the
        #: chrome as quads removed.
        self._ui_pipeline = None
        self._ui_layout = None
        self._ui_sampler = None
        self._ui_nearest_sampler = None
        self._ui_atlas_texture = None
        #: The renderer whose glyph atlas this one draws with (:meth:`share_ui_atlas`).
        self._ui_atlas_owner = None
        self._ui_atlas_size = (1, 1)
        #: The chrome's per-frame GPU resources, kept while the vertices are
        #: the same object. See :meth:`_draw_ui`.
        self._ui_frame_cache = None
        #: What the frame cost and what it submitted. Off unless nerd mode is
        #: on, so the counters cost nothing when nobody is reading them.
        self.stats = FrameStats()

    #: Size of the shared uniform block, in floats: four 4x4 matrices and
    #: (matrix vec4s) + light/fill/fog/intensities/surface/flags/gauss/
    #: meshAnchor/chunkRange. Named because the chrome pass has to bind a
    #: block it never reads, and a short buffer there is a validation error
    #: rather than a blank frame.
    UNIFORM_FLOATS = 4 * 16 + 10 * 4 + 6 * 4 + 3 * 4 + 4 * 4   # +clip, +rotation, +WP7

    #: Where the two per-chunk vec4s sit in that block, in floats. The
    #: container's draw loop patches these into a template rather than
    #: rebuilding the block per chunk; the constants are asserted against
    #: :meth:`_uniforms` on the way in, so a layout change cannot silently
    #: start writing the fog colour instead.
    UNIFORM_MESH_ANCHOR = 4 * 16 + 7 * 4
    UNIFORM_CHUNK_RANGE = 4 * 16 + 8 * 4
    #: `clipInfo` follows the chunk range in the block. Float 100, the
    #: tenth vec4: light, fill, fog, rig, material, flags, gauss (7) then
    #: meshAnchor (8) and chunkRange (9) -- the four clip planes follow at
    #: 104. This was long mis-declared as 104 (the first *plane*), which
    #: nothing consumed until the volume composite pass read it; the failed
    #: NDC-ray patch had been writing the viewport into a dead plane row.
    UNIFORM_CLIP_INFO = 4 * 16 + 9 * 4
    #: Where the placement rotation's three rows start, in floats.
    UNIFORM_CHUNK_ROT = 4 * 16 + 16 * 4

    #: Vertex layout and topology per geometry kind. ``attributes`` are
    #: ``(format, float count)`` in order; the stride follows from them, so a
    #: layout change cannot leave a stale byte offset behind.
    #: The vertex layouts live in :data:`chimol.render.pipelines.PIPELINES`
    #: (registered from :func:`_register_builtin_pipelines` below, with this
    #: class's interleave functions).

    def _pipeline(self, kind: str, mode: str):
        """The render pipeline for (*kind*, *mode*), built on first use."""
        key = (kind, mode)
        hit = self._pipelines.get(key)
        if hit is not None:
            return hit
        spec = PIPELINES.get(kind)
        if spec is None:
            raise KeyError(f"no pipeline registered for kind {kind!r}")
        module = self._shader_modules.get(spec.shader)
        if module is None:
            module = self.device.create_shader_module(code=load_wgsl(spec.shader))
            self._shader_modules[spec.shader] = module
        layout = self._pipeline_layout
        if spec.bind_groups:
            layout = self._layout_for(spec.bind_groups)
        pipeline = self._make_pipeline(module, layout, spec, mode)
        self._pipelines[key] = pipeline
        return pipeline

    def warm_pipelines(self) -> dict:
        """Build the pipelines that are otherwise compiled on first use.

        PRD-128 WP16 ("every pipeline at startup, no first-use hitch"). The
        registry pipelines are already built by the constructor; these are the
        frame's other passes, measured on an M1 Pro at their first use:
        silhouette 39 ms, the HiZ reduction 32 ms (the first frame of a
        streamed container), gauss 3 ms, the motion upscale and the chrome
        1-2 ms each. A window calls this once when it creates its renderer,
        so the cost lands in start-up instead of in the first frame that
        needs one. The container splat pipelines (177 ms) are not warmed: they
        are opt-in (``CHIMOL_CHM_SPLAT``) or SMLM-only.

        On wgpu-native ``create_render_pipeline_async`` is the synchronous
        call under another name (wgpu-native does not implement the async
        entry), so there is nothing to gain from it on the desktop; a page's
        compile is likewise lazy in the driver and is not measured here.

        Returns
        -------
        dict
            Milliseconds per pipeline group, for ``diagnose``-style reports.
        """
        spent = {}
        if str(getattr(self, "antialias", "off") or "off") != "off":
            started = time.perf_counter()
            self._temporal_for_frame()          # builds and warms its passes
            spent["temporal"] = (time.perf_counter() - started) * 1000.0
        for name, build in (
            ("silhouette", self._build_silhouette_pipeline),
            ("hiz", self._hiz_pipeline),
            ("upscale", lambda: self._post_passes()._pipeline("fs_upscale", False)),
            ("ui", self._build_ui_pipeline),
            ("overlay", self._build_overlay_pipeline),
            ("gauss", self._build_gauss_pipelines),
        ):
            started = time.perf_counter()
            try:
                build()
            except Exception:  # noqa: BLE001 - warming is an optimisation only
                continue
            spent[name] = (time.perf_counter() - started) * 1000.0
        return spent

    def _layout_for(self, bind_groups: tuple[str, ...]):
        """A pipeline layout with the uniforms at group 0 and *bind_groups* after."""
        wgpu = self._wgpu
        cache = self.__dict__.setdefault("_extra_layouts", {})
        hit = cache.get(bind_groups)
        if hit is not None:
            return hit[0]
        layouts = [self._bind_layout]
        group_layouts = []
        for name in bind_groups:
            if name == "instances":
                gl = self.device.create_bind_group_layout(entries=[{
                    "binding": 0,
                    "visibility": wgpu.ShaderStage.VERTEX,
                    "buffer": {"type": wgpu.BufferBindingType.read_only_storage},
                }])
            elif name == "instances_points_culled":
                gl = self.device.create_bind_group_layout(entries=[
                    {
                        "binding": index,
                        "visibility": wgpu.ShaderStage.VERTEX,
                        "buffer": {"type": wgpu.BufferBindingType.read_only_storage},
                    }
                    for index in range(3)
                ])
            elif name == "chunk_pool":
                # PRD-128 WP4: the container's pool, chunk table and cluster ids.
                gl = self.device.create_bind_group_layout(entries=[
                    {
                        "binding": index,
                        "visibility": wgpu.ShaderStage.VERTEX,
                        "buffer": {"type": wgpu.BufferBindingType.read_only_storage},
                    }
                    for index in range(3)
                ])
            elif name == "chunk_raster":
                # PRD-130 L3: the two pools, the chunk table, the depth keys
                # and hits the compute rasteriser left, and the frame.
                frag = wgpu.ShaderStage.FRAGMENT
                gl = self.device.create_bind_group_layout(entries=[
                    *({
                        "binding": index,
                        "visibility": frag,
                        "buffer": {"type": wgpu.BufferBindingType.read_only_storage},
                    } for index in range(5)),
                    {"binding": 5, "visibility": frag,
                     "buffer": {"type": wgpu.BufferBindingType.uniform}},
                ])
            elif name == "instances_points":
                gl = self.device.create_bind_group_layout(entries=[
                    {
                        "binding": 0,
                        "visibility": wgpu.ShaderStage.VERTEX,
                        "buffer": {"type": wgpu.BufferBindingType.read_only_storage},
                    },
                    {
                        "binding": 1,
                        "visibility": wgpu.ShaderStage.VERTEX,
                        "buffer": {"type": wgpu.BufferBindingType.read_only_storage},
                    },
                ])
            elif name == "line_rows":
                # The wide-line pull: the line buffer itself, read
                # as storage by the vertex stage.
                gl = self.device.create_bind_group_layout(entries=[{
                    "binding": 0,
                    "visibility": wgpu.ShaderStage.VERTEX,
                    "buffer": {"type": wgpu.BufferBindingType.read_only_storage},
                }])
            else:
                raise KeyError(f"unknown bind group {name!r}")
            group_layouts.append(gl)
            layouts.append(gl)
        layout = self.device.create_pipeline_layout(bind_group_layouts=layouts)
        cache[bind_groups] = (layout, group_layouts)
        return layout

    def _instance_points_group(self, geom):
        """The bind group carrying instanced points transforms AND prototype atoms."""
        wgpu = self._wgpu
        cache = self.__dict__.setdefault("_instance_points_cache", OrderedDict())
        key = (id(geom.instance_transforms), id(geom.positions), id(geom.colors))
        hit = cache.get(key)
        if hit is not None and hit[0] is geom.instance_transforms:
            cache.move_to_end(key)
            return hit[3]

        n = int(geom.instance_transforms.shape[0])
        block = np.empty((n, 24), dtype=np.float32)
        block[:, :16] = np.transpose(geom.instance_transforms, (0, 2, 1)).reshape(n, 16)
        if geom.instance_colors is not None:
            block[:, 16:20] = geom.instance_colors
        else:
            block[:, 16:20] = (0.0, 0.0, 0.0, -1.0)
        block[:, 20] = 0.0
        block[:, 21:24] = 0.0
        inst_buffer = self.device.create_buffer_with_data(data=block, usage=wgpu.BufferUsage.STORAGE)

        # `AtomIn` is twelve floats, not eight: WGSL rounds a struct up to its
        # largest member's alignment, so the trailing `occlusion` scalar carries
        # three floats of padding to keep the array stride at 48. Writing the
        # eight that are *used* bound a 32-byte element against a 48-byte one
        # and wgpu rejected the draw.
        m_atoms = int(geom.positions.shape[0])
        atom_block = np.zeros((m_atoms, 12), dtype=np.float32)
        atom_block[:, :3] = geom.positions
        if geom.radii is not None:
            atom_block[:, 3] = np.asarray(geom.radii, dtype=np.float32).reshape(-1)
        else:
            atom_block[:, 3] = 1.0
        if geom.colors is not None:
            atom_block[:, 4:8] = np.asarray(geom.colors, dtype=np.float32).reshape(m_atoms, -1)[:, :4]
        else:
            atom_block[:, 4:8] = (0.7, 0.7, 0.7, 1.0)
        if geom.occlusion is not None:
            atom_block[:, 8] = np.asarray(geom.occlusion, dtype=np.float32).reshape(m_atoms, -1)[:, 0]
        atom_buffer = self.device.create_buffer_with_data(data=atom_block, usage=wgpu.BufferUsage.STORAGE)

        _layout, group_layouts = self.__dict__["_extra_layouts"][("instances_points",)]
        group = self.device.create_bind_group(
            layout=group_layouts[0],
            entries=[
                {"binding": 0, "resource": {"buffer": inst_buffer, "offset": 0, "size": block.nbytes}},
                {"binding": 1, "resource": {"buffer": atom_buffer, "offset": 0, "size": atom_block.nbytes}},
            ],
        )
        cache[key] = (geom.instance_transforms, inst_buffer, atom_buffer, group)
        while len(cache) > 64:
            cache.popitem(last=False)
        return group

    def _instance_points_buffers(self, geom):
        """``(placements, atoms)`` storage buffers behind :meth:`_instance_points_group`."""
        cache = self.__dict__["_instance_points_cache"]
        key = (id(geom.instance_transforms), id(geom.positions), id(geom.colors))
        hit = cache[key]
        return hit[1], hit[2]

    def _culled_instance_group(self, state, phase: int):
        """Group 1 of the culled instanced draw: placements, atoms, survivors."""
        group = state.get(("draw_group", phase))
        if group is None:
            self._layout_for(("instances_points_culled",))
            _layout, group_layouts = self.__dict__["_extra_layouts"][("instances_points_culled",)]
            inst_buffer, atom_buffer = self._instance_points_buffers(state["geom"])
            out = state["out"][phase]
            group = self.device.create_bind_group(
                layout=group_layouts[0],
                entries=[
                    {"binding": 0, "resource": {"buffer": inst_buffer, "offset": 0, "size": inst_buffer.size}},
                    {"binding": 1, "resource": {"buffer": atom_buffer, "offset": 0, "size": atom_buffer.size}},
                    {"binding": 2, "resource": {"buffer": out, "offset": 0, "size": out.size}},
                ],
            )
            state[("draw_group", phase)] = group
        return group

    def _instance_group(self, geom):
        """The bind group carrying *geom*'s instance transforms (cached per array)."""
        wgpu = self._wgpu
        cache = self.__dict__.setdefault("_instance_cache", OrderedDict())
        key = (id(geom.instance_transforms), id(geom.instance_colors))
        hit = cache.get(key)
        if hit is not None and hit[0] is geom.instance_transforms:
            cache.move_to_end(key)
            return hit[2]
        n = int(geom.instance_transforms.shape[0])
        block = np.empty((n, 20), dtype=np.float32)
        # WGSL mat4x4 is column-major: transpose each row-major (4,4) on the way in.
        block[:, :16] = np.transpose(geom.instance_transforms, (0, 2, 1)).reshape(n, 16)
        if geom.instance_colors is not None:
            block[:, 16:20] = geom.instance_colors
        else:
            block[:, 16:20] = (0.0, 0.0, 0.0, -1.0)     # a < 0: keep the vertex colour
        buffer = self.device.create_buffer_with_data(data=block, usage=wgpu.BufferUsage.STORAGE)
        _layout, group_layouts = self.__dict__["_extra_layouts"][("instances",)]
        group = self.device.create_bind_group(
            layout=group_layouts[0],
            entries=[{"binding": 0, "resource": {"buffer": buffer, "offset": 0, "size": block.nbytes}}],
        )
        cache[key] = (geom.instance_transforms, buffer, group)
        while len(cache) > 64:
            cache.popitem(last=False)
        return group

    def _make_pipeline(self, module, layout, spec, mode: str):
        """Build one render pipeline from a :class:`~chimol.render.pipelines.PipelineSpec`.

        Parameters
        ----------
        module : wgpu.GPUShaderModule
            The compiled shader.
        layout : wgpu.GPUPipelineLayout
            The shared bind-group layout.
        spec : PipelineSpec
            The registry entry.
        mode : str
            ``"opaque"`` (writes depth), ``"blend"`` (tests but does not write
            it, so the near face of a translucent shell does not occlude its own
            far face) or ``"overlay"`` (neither tests nor writes).
        """
        wgpu = self._wgpu
        attributes, offset = [], 0
        for location, (fmt, count) in enumerate(spec.attributes):
            attributes.append(
                {"format": fmt, "offset": offset, "shader_location": location}
            )
            offset += self._format_bytes(fmt)
        return self.device.create_render_pipeline(
            layout=layout,
            vertex={
                "module": module,
                "entry_point": getattr(spec, "vertex_entry", "vs_main"),
                "buffers": [
                    {
                        "array_stride": offset,
                        "step_mode": spec.step_mode,
                        "attributes": attributes,
                    }
                ] if attributes else [],
            },
            depth_stencil={
                "format": wgpu.TextureFormat.depth24plus,
                "depth_write_enabled": mode in ("opaque", "prepass"),
                "depth_compare": (
                    wgpu.CompareFunction.always if mode == "overlay"
                    # `greater_equal` (in Reversed-Z) / `less_equal`, so the colour pass of a
                    # single-layer translucent draw passes exactly where its own pre-pass wrote depth.
                    else (
                        wgpu.CompareFunction.greater_equal if mode == "blend"
                        else wgpu.CompareFunction.greater
                    ) if CHIMOL_REVERSED_Z else (
                        wgpu.CompareFunction.less_equal if mode == "blend"
                        else wgpu.CompareFunction.less
                    )
                ),
            },
            fragment={
                "module": module,
                "entry_point": spec.fragment_entry,
                "targets": [
                    {
                        "format": self.format,
                        # A pre-pass writes depth and no colour.
                        **({"write_mask": 0} if mode == "prepass" else {}),
                        # Straight alpha over the destination. Without this a
                        # surface at `transparency 0.5` draws solid, and the
                        # setting looks unimplemented rather than unblended.
                        "blend": {
                            "color": {
                                "src_factor": wgpu.BlendFactor.src_alpha,
                                "dst_factor": wgpu.BlendFactor.one_minus_src_alpha,
                                "operation": wgpu.BlendOperation.add,
                            },
                            "alpha": {
                                "src_factor": wgpu.BlendFactor.one,
                                "dst_factor": wgpu.BlendFactor.one_minus_src_alpha,
                                "operation": wgpu.BlendOperation.add,
                            },
                        },
                    }
                ],
            },
            primitive={
                "topology": spec.topology,
                # Both faces: a cartoon ribbon is a two-sided sheet, and culling
                # it would delete the inside of every helix.
                "cull_mode": wgpu.CullMode.none,
            },
        )

    # -- interleaving --------------------------------------------------------

    @staticmethod
    def _rgba(geometry) -> np.ndarray:
        """Colours as ``(n, 4)`` float32, opaque where the builder gave RGB."""
        n = geometry.vertex_count
        out = np.ones((n, 4), dtype=np.float32)
        if geometry.colors is not None:
            cols = geometry.colors
            out[:, : min(4, cols.shape[1])] = cols[:, :4]
        return out

    @classmethod
    def _members(cls, geometry) -> np.ndarray | None:
        """The cluster permutation, or ``None`` when geometry is not clustered.

        Per-cluster culling runs on point geometry: the vertex buffer is
        pre-ordered so each cluster is a contiguous run, and the draw loop
        issues one slice per *visible* cluster (``first_instance``). Non-point
        geometry has no table and keeps draw-all behaviour.
        """
        if geometry.cluster is None:
            return None
        return geometry.cluster[0]

    #: Byte width per wgpu vertex format, so a packed layout (``unorm8x4``
    #: colour, 4 bytes) does not silently stride like a float32. Mirrors the
    #: `MeshData.esh` size-assert discipline: the layout the shader reads must
    #: equal the bytes the interleave produces.
    _FORMAT_BYTES = {
        "float32": 4, "float32x2": 8, "float32x3": 12, "float32x4": 16,
        "unorm8": 1, "unorm8x2": 2, "unorm8x4": 4,
        "uint32": 4, "uint16": 2, "sint16": 2,
        "sint16x3": 6, "uint16x3": 6, "sint16x4": 8, "uint16x4": 8,
        # The chunk row's quantised radius + local id: one u16 each, delivered
        # to the shader as a normalised vec2<f32>.
        "unorm16x2": 4, "unorm16x4": 8,
        # The Gaussian row's orientation quaternion.
        "snorm8x4": 4,
    }

    @classmethod
    def _format_bytes(cls, fmt: str) -> int:
        return cls._FORMAT_BYTES.get(fmt, 4)

    @classmethod
    def _stride(cls, spec) -> int:
        """The array stride (bytes) the spec's attributes imply."""
        return sum(cls._format_bytes(fmt) for fmt, _count in spec.attributes)

    @classmethod
    def pack_impostor_rows(cls, logical: np.ndarray) -> np.ndarray:
        """Pack logical ``(n, 9)`` impostor rows into the 24-byte vertex layout.

        ``(0:3) xyz, (3) radius, (4:8) RGBA, (8) occlusion``, floats, becomes
        ``float32x4`` sphere + ``unorm8x4`` colour + ``float32`` occlusion
        (18 -> 24 bytes/instance, ~33% smaller; the browser's upload/read and
        the 256 MB vertex cache both shrink). The GPU feeds the ``unorm8x4``
        straight to the shader's ``vec4<f32>`` in 0..1, so no WGSL changes --
        this is the ``PackColor``/``UnpackColor`` idea from Esoterica's
        ``CommonPacking.esh``, kept as a hardware-normalised vertex format.
        The RGBA is rounded to 8 bits (max error 1/255 per channel, which the
        coarse-LOD and the normal renders both tolerate).
        """
        n = int(logical.shape[0])
        if logical.shape[1] != 9:
            raise ValueError(f"impostor rows must be (n, 9), got {logical.shape}")
        out = np.empty(
            n,
            dtype=np.dtype([
                ("sphere", "<f4", (4,)),   # xyz + radius   @ 0
                ("rgba", "u1", (4,)),      # unorm8x4        @ 16
                ("occ", "<f4"),            # occlusion       @ 20
            ]),
        )
        out["sphere"] = logical[:, 0:4]
        out["rgba"] = cls._pack8(logical[:, 4:8])
        out["occ"] = logical[:, 8]
        return cls._assert_size(out, n * 24)

    @staticmethod
    def _pack8(rgba: np.ndarray) -> np.ndarray:
        """RGBA float 0..1 -> uint8, rounded (max error 1/255 per channel)."""
        return np.clip(np.rint(rgba * 255.0), 0, 255).astype(np.uint8)

    @classmethod
    def _assert_size(cls, arr: np.ndarray, expect: int) -> np.ndarray:
        if int(arr.nbytes) != int(expect):
            raise AssertionError(
                f"packed vertex buffer is {arr.nbytes} bytes, expected {expect}"
            )
        return np.ascontiguousarray(arr)

    @classmethod
    def pack_rows(cls, logical: np.ndarray, kind: str,
                  mesh_encode: Optional[tuple[np.ndarray, float]] = None) -> np.ndarray:
        """Pack a logical float interleave into the packed vertex layout for *kind*.

        The colour slot(s) become ``unorm8x4`` (4 bytes each, normalised by the
        GPU to 0..1 in the shader); geometry/occlusion stay ``float32`` -- except
        a **mesh**, whose position and normal become ``sint16x3`` deltas against
        an anchor at a common scale (Esoterica ``MeshData.esh``): ``(pos -
        anchor)/scale`` and ``normal*32767``, decoded in the shader. Strides are
        all multiples of 4, so the WebGPU vertex-buffer alignment holds.
        """
        n = int(logical.shape[0])
        if n == 0:
            return logical
        if kind in ("impostor", "marker"):
            return cls.pack_impostor_rows(logical)
        if kind in ("mesh", "mesh_instanced"):
            # pos(3)+normal(3) colour(4) occ(1) -> 44 -> 24 bytes. wgpu-native
            # has no `sint16x3` vertex format (KeyError at pipeline build), so
            # each sint16 triple rides in a `sint16x4`, the fourth component
            # spare.
            if mesh_encode is None:
                lo = logical[:, 0:3].min(axis=0)
                scale = max(float((logical[:, 0:3].max(axis=0) - lo).max()) / 32767.0, 1e-6)
            else:
                lo, scale = mesh_encode
                scale = float(scale)
            dq = (logical[:, 0:3] - lo) / scale
            out = np.empty(n, dtype=np.dtype([
                ("posq", "<i2", (4,)), ("nrmq", "<i2", (4,)),
                ("rgba", "u1", (4,)), ("occ", "<f4"),
            ]))
            out["posq"][:, :3] = np.clip(np.rint(dq), -32767, 32767).astype(np.int16)
            out["nrmq"][:, :3] = np.clip(
                np.rint(logical[:, 3:6] * 32767.0), -32767, 32767
            ).astype(np.int16)
            out["rgba"] = cls._pack8(logical[:, 6:10])
            out["occ"] = logical[:, 10]
            return cls._assert_size(out, n * 24)
        if kind in ("line", "line_wide"):
            # position(3) colour(4) -> 28 -> 16 bytes
            out = np.empty(n, dtype=np.dtype([
                ("pos", "<f4", (3,)), ("rgba", "u1", (4,)),
            ]))
            out["pos"] = logical[:, 0:3]
            out["rgba"] = cls._pack8(logical[:, 3:7])
            return cls._assert_size(out, n * 16)
        if kind in ("cylinder", "cylinders"):
            # start(4) end+style(4) colourA(4) colourB(4) occA occB(2)
            # -> 72 -> 44 bytes; the two occlusions are unorm16x2.
            out = np.empty(n, dtype=np.dtype([
                ("a", "<f4", (4,)), ("b", "<f4", (4,)),
                ("rgbaA", "u1", (4,)), ("rgbaB", "u1", (4,)), ("occ", "<u2", (2,)),
            ]))
            out["a"] = logical[:, 0:4]
            out["b"] = logical[:, 4:8]
            out["rgbaA"] = cls._pack8(logical[:, 8:12])
            out["rgbaB"] = cls._pack8(logical[:, 12:16])
            occ = (logical[:, 16:18] if logical.shape[1] >= 18
                   else np.repeat(logical[:, 16:17], 2, axis=1))
            out["occ"] = np.clip(np.rint(occ * 65535.0), 0, 65535).astype(np.uint16)
            return cls._assert_size(out, n * 44)
        # impostor/marker packed by pack_impostor_rows; anything else untouched
        return np.ascontiguousarray(logical)

    @classmethod
    def interleave(cls, geometry) -> np.ndarray:
        """Pack one mesh geometry into the mesh vertex layout.

        Missing attributes are filled rather than branched on in the shader: a
        mesh with no occlusion is a mesh with zero occlusion, and a second
        pipeline for that case would be a second thing to keep at parity.
        """
        n = geometry.vertex_count
        out = np.zeros((n, 11), dtype=np.float32)
        out[:, 0:3] = geometry.positions
        if geometry.normals is not None:
            out[:, 3:6] = geometry.normals
        else:
            out[:, 5] = 1.0
        out[:, 6:10] = cls._rgba(geometry)
        if geometry.occlusion is not None:
            out[:, 10] = geometry.occlusion[:, 0]
        return np.ascontiguousarray(out)

    @classmethod
    def interleave_impostors(cls, geometry) -> np.ndarray:
        """Pack point geometry into the per-instance impostor layout.

        A radius comes from one of two places, and they mean different things.
        ``radii`` is a distance in the model -- a bead's own size, which grows as
        the camera approaches. ``meta["size"]`` is the OpenGL backend's
        ``gl_PointSize``, a **diameter in pixels**, which is why it is halved
        here: the shader intersects a sphere and a sphere is described by its
        radius, so converting at the boundary keeps one convention inside.

        Parameters
        ----------
        geometry : PackedGeometry
            ``kind == "points"``.

        Returns
        -------
        numpy.ndarray
            ``(n, 9)`` float32: centre xyz, radius, RGBA, occlusion.
        """
        n = geometry.vertex_count
        perm = cls._members(geometry)
        pos = geometry.positions[perm] if perm is not None else geometry.positions
        out = np.zeros((n, 9), dtype=np.float32)
        out[:, 0:3] = pos
        if geometry.radii is not None:
            out[:, 3] = geometry.radii[perm][:, 0] if perm is not None else geometry.radii[:, 0]
        else:
            size = float(geometry.meta.get("size", 2.0 * cls.DEFAULT_POINT_RADIUS))
            out[:, 3] = 0.5 * size
        rgba = cls._rgba(geometry)
        if perm is not None:
            rgba = rgba[perm]
        out[:, 4:8] = rgba
        if geometry.occlusion is not None:
            occ = geometry.occlusion
            out[:, 8] = occ[perm][:, 0] if perm is not None else occ[:, 0]
        return np.ascontiguousarray(out)

    @classmethod
    def interleave_cylinders(cls, geometry) -> np.ndarray:
        """Pack bond geometry into the per-instance cylinder layout.

        Parameters
        ----------
        geometry : PackedGeometry
            ``kind == "cylinders"``: ``positions`` holds the two ends of each
            bond consecutively, so it has twice as many rows as there are
            bonds, and ``colors`` matches it end for end.

        Returns
        -------
        numpy.ndarray
            ``(k, 18)`` float32: start+radius, end+style, both colours, the
            occlusion at the start and at the end.

        Notes
        -----
        The radius comes from ``radii`` per bond, or from ``meta["radius"]`` for
        the ordinary case where every stick is the same width. It is a distance
        in the model, always -- a stick that changed thickness with the camera
        would be a different bond at every zoom.

        Column 7, the end row's spare ``w``, is the end style (PRD-128 WP18;
        :meth:`cap_bits_per_row`). Columns 16 and 17 are the occlusion at the start
        and at the end; the shader takes each on its own half, or blends them
        along a gradient half.
        """
        positions = np.asarray(geometry.positions, dtype=np.float32).reshape(-1, 3)
        count = positions.shape[0] // 2
        out = np.zeros((count, 18), dtype=np.float32)
        if count == 0:
            return out

        out[:, 0:3] = positions[0::2]
        out[:, 4:7] = positions[1::2]
        radii = (np.asarray(geometry.radii, dtype=np.float32).reshape(-1)
                 if geometry.radii is not None else None)
        if radii is not None and radii.shape[0] >= 2 * count:
            # One radius per end row (what `Geometry` validates against the
            # positions): the bond takes its start's (pseudobonds, PRD-128).
            out[:, 3] = radii[0:2 * count:2]
        elif radii is not None and radii.shape[0] >= count:
            out[:, 3] = radii[:count]
        else:
            out[:, 3] = float(geometry.meta.get("radius", 0.25))
        out[:, 7] = cls.cap_bits_per_row(geometry.meta, count)

        colours = cls._rgba(geometry)
        if colours is not None and colours.shape[0] >= 2 * count:
            out[:, 8:12] = colours[0::2][:count]
            out[:, 12:16] = colours[1::2][:count]
        else:
            out[:, 8:16] = 1.0
        if geometry.occlusion is not None:
            occlusion = np.asarray(geometry.occlusion, dtype=np.float32).reshape(-1)
            if occlusion.size >= 2 * count:
                out[:, 16] = occlusion[0::2][:count]
                out[:, 17] = occlusion[1::2][:count]
            elif occlusion.size >= count:
                out[:, 16] = occlusion[:count]
                out[:, 17] = occlusion[:count]
        return np.ascontiguousarray(out)

    @staticmethod
    def cap_bits_per_row(meta, count: int) -> np.ndarray:
        """The end style bits of each cylinder row (``geometry.primitives``)."""
        from ..geometry.primitives import cap_bits_per_row  # noqa: PLC0415

        return cap_bits_per_row(meta, count).astype(np.float32)

    @classmethod
    def interleave_lines(cls, geometry) -> np.ndarray:
        """Pack line geometry into the line vertex layout: position, RGBA.

        Line geometry that carries ``indices`` is expanded here: the pipeline
        draws a non-indexed line list, and for years every line builder
        pre-paired its vertices so nobody noticed that an *indexed* line
        geometry — the map's wireframe, welded vertices plus an edge list —
        was being drawn as chords between whichever vertices happened to be
        adjacent in the array. That scribble was the reported "mesh is
        broken".
        """
        positions = geometry.positions
        colors = cls._rgba(geometry)
        if geometry.indices is not None:
            pairs = np.asarray(geometry.indices).reshape(-1)
            positions = positions[pairs]
            colors = colors[pairs]
        out = np.zeros((len(positions), 7), dtype=np.float32)
        out[:, 0:3] = positions
        out[:, 3:7] = colors
        return np.ascontiguousarray(out)

    def _uniforms(self, mvp, view, proj, normal_matrix, fog_end, fog_scale,
                  fog_color, two_sided, opacity, point_scale, world_radius,
                  rig: LightRig, gauss: Sequence[float] = (2.0, 0.5, 1.0, 0.0),
                  unlit: bool = False,
                  mesh_encode: Optional[tuple[np.ndarray, float]] = None,
                  chunk_range: Sequence[float] = (0.0, 0.0, 1.0, 0.0),
                  clip_plane: Optional[Sequence[float]] = None,
                  chunk_rot: Optional[Sequence[float]] = None,
                  vis_base: int = 0, mask_bias: float = 0.0) -> bytes:
        def m(a):
            # WGSL matrices are column-major; numpy is row-major.
            return np.ascontiguousarray(np.asarray(a, np.float32).T).tobytes()

        b = bytearray()
        b += m(mvp) + m(view) + m(proj) + m(normal_matrix)
        b += np.array([*rig.light_dir, 0.0], np.float32).tobytes()
        b += np.array([*rig.fill_dir, 0.0], np.float32).tobytes()
        # PRD-128 WP7: `lighting depth_cue_color=` fogs towards a colour of
        # its own instead of the background.
        fog_color = self.__dict__.get("_fog_colour") or fog_color
        b += np.array([*list(fog_color)[:3], float(fog_end)], np.float32).tobytes()
        b += np.array([rig.key, rig.fill, rig.ambient, rig.specular], np.float32).tobytes()
        b += np.array(
            [rig.shininess, rig.rim_strength, rig.rim_power, float(fog_scale)],
            np.float32,
        ).tobytes()
        b += np.array(
            [
                1.0 if two_sided else 0.0,
                float(opacity),
                float(point_scale),
                1.0 if world_radius else 0.0,
            ],
            np.float32,
        ).tobytes()
        # The screen-space Gaussian surface: decay, iso level, opacity. The
        # fourth slot is the unlit flag (volume-image slices) -- spare here,
        # and a new uniform block for one bit would touch every pipeline.
        gauss_vals = (list(gauss)[:4] + [0.0] * 4)[:4]
        if unlit:
            gauss_vals[3] = 1.0
        b += np.array(gauss_vals, np.float32).tobytes()
        # Mesh compression anchor/scale (xyz, w=scale; 0s when not compressed).
        if mesh_encode is not None and mesh_encode[0] is not None:
            anchor, scale = mesh_encode
            b += np.array([*anchor, float(scale)], np.float32).tobytes()
        else:
            b += np.array([0.0, 0.0, 0.0, 0.0], np.float32).tobytes()
        # The .chm.pto chunk row's radius range (x = r_min, y = r_max - r_min;
        # the row's u16 arrives unorm-normalised) and z, the bead multiplier a
        # level mid-handover is drawn at. The default is 1: a pipeline that
        # knows nothing about any of this draws the radius it was given.
        cr = (list(chunk_range) + [0.0, 0.0, 1.0, 0.0])[:4]
        b += np.array(cr, np.float32).tobytes()
        # The section planes, already in view space (see `shading.wgsl`):
        # a count, then four slots. `clip_plane` takes either one plane or a
        # sequence of them, so the single-plane callers need no change.
        planes = [] if not clip_plane else (
            [list(clip_plane)] if np.ndim(clip_plane) == 1 else
            [list(p) for p in clip_plane]
        )
        planes = [p for p in planes if len(p) >= 4][:6]
        # z: the visibility-buffer id base of this draw, as raw
        # bits -- the shader reads it back with `bitcast<u32>`.
        # w: the selection mask's relative depth nudge (WP2 halo), 0 elsewhere.
        caps = 16.0 if (planes and self.__dict__.get("_section_caps", False)) else 0.0
        clip_info = np.array([float(len(planes)) + caps, float(self.CEL_BANDS), 0.0,
                              float(mask_bias)], np.float32)
        clip_info.view(np.uint32)[2] = np.uint32(vis_base)
        b += clip_info.tobytes()
        for index in range(6):
            row = planes[index][:4] if index < len(planes) else [0.0, 0.0, 0.0, 0.0]
            b += np.array(row, np.float32).tobytes()
        # The chunk placement's rotation, row-major, one vec4 a row. Identity
        # when the chunk is not a placement of a shared prototype.
        rot = (np.asarray(chunk_rot, dtype=np.float32).reshape(3, 3)
               if chunk_rot is not None else np.eye(3, dtype=np.float32))
        for index in range(3):
            b += np.array([*rot[index], 0.0], np.float32).tobytes()
        # PRD-128 WP7: light colours and the material's reflectivities.
        b += np.array([*getattr(rig, "key_color", (1.0, 1.0, 1.0))[:3], 0.0], np.float32).tobytes()
        b += np.array([*getattr(rig, "fill_color", (1.0, 1.0, 1.0))[:3], 0.0], np.float32).tobytes()
        b += np.array([*getattr(rig, "ambient_color", (1.0, 1.0, 1.0))[:3], 0.0], np.float32).tobytes()
        b += np.array([float(getattr(rig, "diffuse", 1.0)),
                       float(getattr(rig, "ambient_reflectivity", 1.0)), 0.0, 0.0],
                      np.float32).tobytes()
        return bytes(b)

    def _build_gauss_pipelines(self):
        """Build the two Gaussian-surface pipelines, once, on first use.

        Returns
        -------
        tuple
            ``(splat pipeline, resolve pipeline)``.

        Notes
        -----
        The splat blends **additively into an offscreen RGBA16F target** -- one
        for the density-weighted colour and one for the density itself -- with
        no depth attachment at all. Both halves of that matter: a sum that is
        not additive depends on the order the instances happen to be in, and a
        depth test would let the nearest atom hide the ones behind it, which is
        the opposite of accumulating a field.

        The resolve then reads that target as a texture. It cannot be the same
        pass: a texture cannot be sampled while it is attached.
        """
        wgpu = self._wgpu
        if self._gauss_pipelines is not None:
            return self._gauss_pipelines

        splat_module = self.device.create_shader_module(
            code=load_wgsl("gauss_splat.wgsl")
        )
        # **The packed impostor row, 24 bytes.** This pass binds the buffer
        # `_vertex_buffer(geom, "impostor")` builds, and that has packed its
        # colour to `unorm8x4` since `pack_impostor_rows` was introduced -- the
        # 36-byte float layout declared here outlived it, so a scene Gaussian
        # surface failed at submit with "instance N extends beyond limit 2N/3".
        stride = 24
        splat = self.device.create_render_pipeline(
            layout=self.device.create_pipeline_layout(
                bind_group_layouts=[self._bind_layout]
            ),
            vertex={
                "module": splat_module,
                "entry_point": "vs_main",
                "buffers": [
                    {
                        "array_stride": stride,
                        # The spec string, as every other pipeline here uses: the seam
                        # states only the constants the engine needs, and a
                        # binding-specific enum is what it exists to avoid.
                        "step_mode": "instance",
                        "attributes": [
                            {"format": "float32x4", "offset": 0, "shader_location": 0},
                            # Hardware-normalised into the shader's `vec4<f32>`.
                            {"format": "unorm8x4", "offset": 16, "shader_location": 1},
                            {"format": "float32", "offset": 20, "shader_location": 2},
                        ],
                    }
                ],
            },
            # Declared, inert: see `_accumulate_gauss`. The pass has a depth
            # buffer because the container needs one, and a pipeline that does
            # not mention it cannot be set in that pass at all.
            depth_stencil={
                "format": wgpu.TextureFormat.depth24plus,
                "depth_write_enabled": False,
                "depth_compare": wgpu.CompareFunction.always,
            },
            fragment={
                "module": splat_module,
                "entry_point": "fs_main",
                "targets": [
                    {"format": _GAUSS_FORMAT, "blend": _ADDITIVE},
                    # The density-weighted depth, accumulated alongside. A field
                    # alone saturates in the interior and its gradient goes to
                    # zero, which draws a flat silhouette with a lit rim; the
                    # depth is what places the surface in the scene.
                    {"format": _GAUSS_DEPTH_FORMAT, "blend": _ADDITIVE},
                    # And its normal; see `_GAUSS_NORMAL_FORMAT`.
                    {"format": _GAUSS_NORMAL_FORMAT, "blend": _ADDITIVE},
                ],
            },
            primitive={"topology": wgpu.PrimitiveTopology.triangle_list},
        )

        if self._gauss_layout is None:
            self._gauss_layout = self.device.create_bind_group_layout(
                entries=[
                    {
                        "binding": 0,
                        "visibility": wgpu.ShaderStage.FRAGMENT,
                        "texture": {"sample_type": wgpu.TextureSampleType.float},
                    },
                    {
                        "binding": 1,
                        "visibility": wgpu.ShaderStage.FRAGMENT,
                        "sampler": {"type": wgpu.SamplerBindingType.filtering},
                    },
                    {
                        "binding": 2,
                        "visibility": wgpu.ShaderStage.FRAGMENT,
                        "texture": {"sample_type": wgpu.TextureSampleType.float},
                    },
                    # The density-weighted normal; see `_GAUSS_NORMAL_FORMAT`.
                    {
                        "binding": 3,
                        "visibility": wgpu.ShaderStage.FRAGMENT,
                        "texture": {"sample_type": wgpu.TextureSampleType.float},
                    },
                ]
            )
        resolve_module = self.device.create_shader_module(
            code=load_wgsl("gauss_resolve.wgsl")
        )
        resolve = self.device.create_render_pipeline(
            layout=self.device.create_pipeline_layout(
                bind_group_layouts=[self._bind_layout, self._gauss_layout]
            ),
            vertex={"module": resolve_module, "entry_point": "vs_main", "buffers": []},
            depth_stencil={
                "format": wgpu.TextureFormat.depth24plus,
                "depth_write_enabled": True,
                "depth_compare": (
                    wgpu.CompareFunction.greater if CHIMOL_REVERSED_Z else wgpu.CompareFunction.less
                ),
            },
            fragment={
                "module": resolve_module,
                "entry_point": "fs_main",
                "targets": [
                    {
                        "format": self.format,
                        "blend": {
                            "color": {
                                "src_factor": wgpu.BlendFactor.src_alpha,
                                "dst_factor": wgpu.BlendFactor.one_minus_src_alpha,
                                "operation": wgpu.BlendOperation.add,
                            },
                            "alpha": {
                                "src_factor": wgpu.BlendFactor.one,
                                "dst_factor": wgpu.BlendFactor.one_minus_src_alpha,
                                "operation": wgpu.BlendOperation.add,
                            },
                        },
                    }
                ],
            },
            primitive={"topology": wgpu.PrimitiveTopology.triangle_list},
        )
        self._gauss_sampler = self.device.create_sampler(
            mag_filter=wgpu.FilterMode.linear, min_filter=wgpu.FilterMode.linear
        )
        self._gauss_pipelines = (splat, resolve)
        return self._gauss_pipelines

    def _chunk_splat_pipeline(self, gauss: bool = False, prepass: bool = False,
                              data: bool = False, leaf: bool = False):
        """The container's rows, splatted into the same accumulation field.

        Same targets and the same `one, one` blend as `_build_gauss_pipelines`
        -- it is the same field -- but the vertex layout is the **12-byte
        streaming row** rather than the 36-byte scene instance, so a chunk goes
        from disk to this pass without being repacked.

        ``data`` is the SMLM shape (sigma as stored, per-row opacity, no
        stand-in stretch or gain, no depth prepass -- a cloud accumulates
        through itself). Within it, ``leaf`` picks the EWA path (identity
        orientation, a projected 2-D gaussian -- the cheap, honest one) and
        its absence keeps the general anisotropic path for parent levels.
        """
        cache = self.__dict__.setdefault("_chunk_splat", {})
        built = cache.get((gauss, prepass, data, leaf))
        if built is not None:
            return built
        wgpu = self._wgpu
        module = self.device.create_shader_module(code=load_wgsl("chunk_splat.wgsl"))
        layout = (
            {
                "array_stride": CHUNK_GAUSS_ROW_BYTES,
                "step_mode": "instance",
                "attributes": [
                    {"format": "sint16x4", "offset": 0, "shader_location": 0},
                    {"format": "unorm8x4", "offset": 8, "shader_location": 1},
                    {"format": "unorm16x4", "offset": 12, "shader_location": 2},
                    {"format": "snorm8x4", "offset": 20, "shader_location": 3},
                ],
            } if (gauss or data) else {
                "array_stride": CHUNK_ROW_BYTES,
                "step_mode": "instance",
                "attributes": [
                    {"format": "sint16x4", "offset": 0, "shader_location": 0},
                    {"format": "unorm8x4", "offset": 8, "shader_location": 1},
                ],
            }
        )
        if data:
            vertex_entry = "vs_smlm" if leaf else "vs_smlm_lod"
            fragment_entry = "fs_smlm_field" if leaf else "fs_smlm_field_lod"
        elif prepass:
            # The front-depth prepass: the fragments write `frag_depth`,
            # which is the whole of what it is for -- the accumulation then
            # tests its slab against that surface. The colour entry points
            # would write nothing here (their targets are write-masked off)
            # and the depth buffer would stay cleared.
            vertex_entry = "vs_gauss_depth" if gauss else "vs_depth"
            fragment_entry = "fs_gauss_depth_frag" if gauss else "fs_depth"
        else:
            vertex_entry = "vs_gauss" if gauss else "vs_main"
            fragment_entry = "fs_gauss_field" if gauss else "fs_main"
        built = self.device.create_render_pipeline(
            layout=self._pipeline_layout,
            depth_stencil={
                "format": wgpu.TextureFormat.depth24plus,
                # The prepass writes the front; the accumulation tests against
                # it and writes nothing, so every splat at the front surface
                # contributes and the ones behind it do not. The data mode
                # accumulates through everything -- a cloud has no front.
                "depth_write_enabled": bool(prepass) and not data,
                "depth_compare": (
                    wgpu.CompareFunction.greater if CHIMOL_REVERSED_Z
                    else wgpu.CompareFunction.less
                ) if prepass and not data else (
                    (
                        wgpu.CompareFunction.greater_equal if CHIMOL_REVERSED_Z
                        else wgpu.CompareFunction.less_equal
                    ) if self.SPLAT_PREPASS and not data
                    else wgpu.CompareFunction.always
                ),
            },
            vertex={
                "module": module,
                "entry_point": vertex_entry,
                "buffers": [layout],
            },
            fragment={
                "module": module,
                "entry_point": fragment_entry,
                "targets": [
                    # A prepass writes depth and no colour.
                    {"format": _GAUSS_FORMAT, "blend": _ADDITIVE,
                     **({"write_mask": 0} if prepass else {})},
                    {"format": _GAUSS_DEPTH_FORMAT, "blend": _ADDITIVE,
                     **({"write_mask": 0} if prepass else {})},
                    {"format": _GAUSS_NORMAL_FORMAT, "blend": _ADDITIVE,
                     **({"write_mask": 0} if prepass else {})},
                ],
            },
            primitive={"topology": wgpu.PrimitiveTopology.triangle_list},
        )
        cache[(gauss, prepass, data, leaf)] = built
        # Which entry points this pipeline got -- a regression asserted the
        # prepass ones by name after a rewrite silently replaced the
        # depth-writing fragments with the colour ones, and the front-depth
        # slab then rejected half the picture (black rims around every
        # splat in the gigastream demo).
        self.__dict__.setdefault("_chunk_splat_entries", {})[
            (gauss, prepass, data, leaf)] = (vertex_entry, fragment_entry)
        return built

    def _build_overlay_pipeline(self):
        """Build the screen-space chrome pipeline, once, on first use.

        Lazily, because a headless comparison never draws chrome and the
        texture bind-group layout is the only thing in this class that a
        molecule-only render does not need.
        """
        wgpu = self._wgpu
        if self._overlay_pipeline is not None:
            return self._overlay_pipeline

        self._overlay_layout = self.device.create_bind_group_layout(
            entries=[
                {
                    "binding": 0,
                    "visibility": wgpu.ShaderStage.FRAGMENT,
                    "texture": {"sample_type": wgpu.TextureSampleType.float},
                },
                {
                    "binding": 1,
                    "visibility": wgpu.ShaderStage.FRAGMENT,
                    "sampler": {"type": wgpu.SamplerBindingType.filtering},
                },
            ]
        )
        module = self.device.create_shader_module(code=load_wgsl("overlay.wgsl"))
        self._overlay_pipeline = self.device.create_render_pipeline(
            layout=self.device.create_pipeline_layout(
                # Group 0 is the shared uniform block. The chrome does not read
                # it, but the layouts must line up with the shared prelude's
                # `@group(0) @binding(0)` declaration, which every shader gets.
                bind_group_layouts=[self._static_bind_layout, self._overlay_layout]
            ),
            vertex={"module": module, "entry_point": "vs_overlay", "buffers": []},
            # No depth attachment: this runs in the second pass, which samples
            # the depth buffer the first one wrote and therefore cannot have it
            # attached.
            fragment={
                "module": module,
                "entry_point": "fs_overlay",
                "targets": [
                    {
                        "format": self.format,
                        # Premultiplied: the image arrives that way, and
                        # `src_alpha` on top of that would darken every
                        # antialiased glyph edge twice.
                        "blend": {
                            "color": {
                                "src_factor": wgpu.BlendFactor.one,
                                "dst_factor": wgpu.BlendFactor.one_minus_src_alpha,
                                "operation": wgpu.BlendOperation.add,
                            },
                            "alpha": {
                                "src_factor": wgpu.BlendFactor.one,
                                "dst_factor": wgpu.BlendFactor.one_minus_src_alpha,
                                "operation": wgpu.BlendOperation.add,
                            },
                        },
                    }
                ],
            },
            primitive={"topology": wgpu.PrimitiveTopology.triangle_list},
        )
        self._overlay_sampler = self.device.create_sampler(
            mag_filter=wgpu.FilterMode.nearest, min_filter=wgpu.FilterMode.nearest
        )
        return self._overlay_pipeline

    def _build_ui_pipeline(self):
        """Build the chrome-quad pipeline, once, on first use.

        One pipeline for the whole panel: rectangles sample the glyph atlas's
        opaque block, so there is no second pipeline for solid fills and no
        "is this text" branch in the fragment shader.
        """
        wgpu = self._wgpu
        if self._ui_pipeline is not None:
            return self._ui_pipeline

        # emtk's own definition of `ui.wgsl`'s group 1, not a copy: a copy
        # went stale when the shader gained its nearest sampler (binding 5),
        # the pipeline stopped validating and the window came up magenta.
        from emtk.wgpu_host import ui_bind_group_layout_entries

        self._ui_layout = self.device.create_bind_group_layout(
            entries=ui_bind_group_layout_entries()
        )
        module = self.device.create_shader_module(code=load_wgsl("ui.wgsl"))
        stride = 4 * UI_FLOATS_PER_VERTEX
        self._ui_pipeline = self.device.create_render_pipeline(
            layout=self.device.create_pipeline_layout(
                bind_group_layouts=[self._static_bind_layout, self._ui_layout]
            ),
            vertex={
                "module": module,
                "entry_point": "vs_ui",
                "buffers": [
                    {
                        "array_stride": stride,
                        "step_mode": "vertex",
                        "attributes": [
                            # position, uv, colour, clip box
                            {"format": "float32x2", "offset": 0, "shader_location": 0},
                            {"format": "float32x2", "offset": 8, "shader_location": 1},
                            {"format": "float32x4", "offset": 16, "shader_location": 2},
                            {"format": "float32x4", "offset": 32, "shader_location": 3},
                        ],
                    }
                ],
            },
            # No depth attachment: this rides in the second pass, which samples
            # the depth the first one wrote.
            fragment={
                "module": module,
                "entry_point": "fs_ui",
                "targets": [
                    {
                        "format": self.format,
                        # Premultiplied, as `ui.wgsl` outputs and as the chrome
                        # has always been composited.
                        "blend": {
                            "color": {
                                "src_factor": wgpu.BlendFactor.one,
                                "dst_factor": wgpu.BlendFactor.one_minus_src_alpha,
                                "operation": wgpu.BlendOperation.add,
                            },
                            "alpha": {
                                "src_factor": wgpu.BlendFactor.one,
                                "dst_factor": wgpu.BlendFactor.one_minus_src_alpha,
                                "operation": wgpu.BlendOperation.add,
                            },
                        },
                    }
                ],
            },
            primitive={"topology": wgpu.PrimitiveTopology.triangle_list},
        )
        # Linear, unlike the overlay's nearest: the atlas is baked at 4x and
        # sampled down, so filtering is what turns supersampled coverage into a
        # smooth edge rather than a stair.
        from emtk.wgpu_host import ui_samplers

        self._ui_sampler, self._ui_nearest_sampler = ui_samplers(self.device)
        return self._ui_pipeline

    def share_ui_atlas(self, owner) -> None:
        """Draw text with the atlas texture of ``owner``, a renderer on the same device.

        A picture (`png`, each frame of `movie`) is drawn by a renderer of its
        own. With a figure overlay or a 3-D label in the scene each one read,
        decoded and uploaded the 62 MB atlas again, which took most of the frame.
        """
        if owner is not self and getattr(owner, "device", None) is self.device:
            self._ui_atlas_owner = owner

    def upload_ui_atlas(self):
        """Upload the glyph atlas, once, and return its texture.

        Returns
        -------
        object
            A ``GPUTexture``. Cached: the atlas is immutable and re-uploading it
            per frame would put the cost back that drawing quads removed.
        """
        if self._ui_atlas_texture is not None:
            return self._ui_atlas_texture
        owner = self._ui_atlas_owner
        if owner is not None:
            self._ui_atlas_texture = owner.upload_ui_atlas()
            self._ui_atlas_size = owner._ui_atlas_size
            self._ui_atlas_baked_height = owner._ui_atlas_baked_height
            # The glyphs drawn into it so far; what comes later each renderer writes itself.
            self._ui_glyph_version = getattr(owner, "_ui_glyph_version", None)
            return self._ui_atlas_texture

        wgpu = self._wgpu
        from emtk.font import load_atlas

        atlas = load_atlas()
        image = _read_atlas_rgba(atlas.image_path)
        baked_height, width = image.shape[:2]
        # Taller than the baked image: the rows underneath are the runtime
        # glyph cache, where anything outside the baked charset is rasterised
        # on first use. One texture with two halves, because the shader samples
        # one and should not learn about a second.
        height = max(int(atlas.texture_height), baked_height)
        texture = self.device.create_texture(
            size=(width, height, 1),
            format=wgpu.TextureFormat.rgba8unorm,
            usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST,
        )
        self.device.queue.write_texture(
            {"texture": texture, "origin": (0, 0, 0)},
            image,
            {"bytes_per_row": width * 4, "rows_per_image": baked_height},
            (width, baked_height, 1),
        )
        self._ui_atlas_size = (width, height)
        self._ui_atlas_baked_height = baked_height
        self._ui_atlas_texture = texture
        return texture

    def _flush_glyph_cache(self, texture) -> bool:
        """Upload glyphs rasterised since this texture was last written.

        Tracked **per texture**, by the cache's version rather than by a dirty
        list: a list that is consumed can only ever feed one consumer, and
        there are several devices in play -- a window and an offscreen grab,
        each with its own texture. The window drew Japanese and the grab drew
        blanks, which is exactly what a consumed list does.

        Returns
        -------
        bool
            Whether anything was written. The chrome's frame cache treats a
            write as a reason to rebuild: the texels behind an unchanged bind
            group did move, and while that cannot in practice happen without
            the quads changing too, "in practice" is the wrong standard for a
            cache that would otherwise show a stale glyph.
        """
        from emtk.font import load_atlas

        cache = load_atlas().cache
        if cache is None or cache.version == getattr(self, "_ui_glyph_version", None):
            return False
        rows = cache.image.shape[0]
        baked = int(getattr(self, "_ui_atlas_baked_height", 0))
        if rows <= 0 or baked <= 0:
            return False
        patch = np.ascontiguousarray(cache.image)
        self.device.queue.write_texture(
            {"texture": texture, "origin": (0, baked, 0)},
            patch,
            {"bytes_per_row": patch.shape[1] * 4, "rows_per_image": rows},
            (patch.shape[1], rows, 1),
        )
        self._ui_glyph_version = cache.version
        return True

    def _chrome_image_atlas_texture(self):
        """The image atlas texture, created once and flushed incrementally.

        Dirty rectangles are uploaded before the chrome draw (the same
        before-not-after rule as the glyph cache: a pane that changed while
        the quads were built is needed by *this* frame).
        """
        wgpu = self._wgpu
        from .chrome_images import image_atlas

        atlas = image_atlas()
        cached = self.__dict__.get("_ui_image_tex")
        if cached is None or cached[1] != (atlas.width, atlas.height):    # it grows
            texture = self.device.create_texture(
                size=(atlas.width, atlas.height, 1),
                format=wgpu.TextureFormat.rgba8unorm,
                usage=(wgpu.TextureUsage.TEXTURE_BINDING
                       | wgpu.TextureUsage.COPY_DST),
            )
            cached = self.__dict__["_ui_image_tex"] = (
                texture, (atlas.width, atlas.height), 0)
        texture, size, version = cached
        if version != atlas.version:
            dirty, new_version = atlas.dirty_since(version)
            if dirty is None:                  # log pruned: whole atlas
                dirty = [(0, 0, atlas.width, atlas.height)]
            for x, y, w, h in dirty:
                patch = np.ascontiguousarray(atlas.pixels[y:y + h, x:x + w])
                self.device.queue.write_texture(
                    {"texture": texture, "origin": (x, y, 0)},
                    patch,
                    {"bytes_per_row": patch.shape[1] * 4,
                     "rows_per_image": patch.shape[0]},
                    (patch.shape[1], patch.shape[0], 1),
                )
            cached = self.__dict__["_ui_image_tex"] = (
                texture, size, new_version)
        return texture

    def _draw_ui(self, render_pass, vertices: np.ndarray, slot: Optional[str] = None) -> list:
        """Draw the chrome quads; returns the resources to keep alive.

        Notes
        -----
        The buffers and bind groups are **kept while the chrome does not
        change**, which is most frames: ``canvas_base._chrome_quads`` already
        returns the *same array object* until its fingerprint moves, so the
        cache key is that object's identity -- held, so the identity cannot be
        recycled by a freed array landing at the same address.

        Without it, a frame in which nothing about the panel changed still
        allocated a 600 kB vertex buffer, two uniform buffers, two bind groups
        and a texture view, and uploaded the same 150,000 floats again. That is
        driver work in the frame's critical path to reproduce a byte-identical
        result, and it is invisible in a Python profile because almost all of
        it happens below the binding.
        """
        wgpu = self._wgpu
        pipeline = self._build_ui_pipeline()
        texture = self.upload_ui_atlas()
        # Before the draw, not after: a glyph rasterised while the quads were
        # being built is needed by *this* frame, and uploading it next frame
        # shows one frame of the wrong texels.
        changed = self._flush_glyph_cache(texture)
        # The image atlas, same rule (a pane that changed while the quads
        # were built belongs to this frame).
        image_texture = self._chrome_image_atlas_texture()
        from .chrome_images import image_atlas as _chrome_atlas

        image_version = _chrome_atlas().version
        if image_version != getattr(self, "_ui_image_drawn_version", None):
            changed = True
            self._ui_image_drawn_version = image_version

        # PRD-128 WP10: the figure overlays draw through here too, each under
        # its own cache slot -- one slot for two arrays would rebuild both
        # every frame.
        cache_name = "_ui_frame_cache" if slot is None else f"_ui_frame_cache_{slot}"
        cached = self.__dict__.get(cache_name)
        if (
            cached is not None
            and cached[0] is vertices
            and cached[1] == (self.width, self.height, self._ui_atlas_size)
            and cached[2] is texture
            and not changed
        ):
            keep = cached[3]
            vbo, bind, group0, count = keep[0], keep[3], keep[4], cached[4]
            render_pass.set_pipeline(pipeline)
            render_pass.set_bind_group(0, group0)
            render_pass.set_bind_group(1, bind)
            render_pass.set_vertex_buffer(0, vbo)
            render_pass.draw(count, 1, 0, 0)
            self.stats.draw("chrome", 1, count)
            self.stats.count("chrome_quads", count // 6)
            self.stats.count("chrome_bytes", int(vertices.nbytes))
            return list(keep)

        data = np.ascontiguousarray(vertices, dtype=np.float32)
        vbo = self.device.create_buffer_with_data(
            data=data, usage=wgpu.BufferUsage.VERTEX
        )
        # Viewport in pixels and the two atlases' sizes in texels; the shader
        # needs them to turn a pixel-space quad into clip space and a texel
        # into a uv.
        uniforms = np.array(
            [float(self.width), float(self.height),
             float(self._ui_atlas_size[0]), float(self._ui_atlas_size[1]),
             float(image_texture is not None
                   and _chrome_atlas().width or 1.0),
             float(image_texture is not None
                   and _chrome_atlas().height or 1.0)],
            dtype=np.float32,
        )
        from emtk.wgpu_host import ui_bind_group_entries

        ubo_ui = self.device.create_buffer_with_data(
            data=uniforms, usage=wgpu.BufferUsage.UNIFORM
        )
        bind = self.device.create_bind_group(
            layout=self._ui_layout,
            entries=ui_bind_group_entries(
                ubo_ui, texture.create_view(), image_texture.create_view(),
                self._ui_sampler, self._ui_nearest_sampler,
            ),
        )
        # As with the overlay: group 0 is declared by the shared prelude every
        # shader carries, so it must be bound even though the chrome never
        # reads it.
        ubo = self.device.create_buffer_with_data(
            data=np.zeros(self.UNIFORM_FLOATS, dtype=np.float32),
            usage=wgpu.BufferUsage.UNIFORM,
        )
        group0 = self.device.create_bind_group(
            # The ui pipeline's plain (non-ring) group-0 layout; an object that
            # only carries `_bind_layout` (a test double of the chrome cache)
            # gets that one.
            layout=self.__dict__.get("_static_bind_layout", self._bind_layout),
            entries=[
                {"binding": 0,
                 "resource": {"buffer": ubo, "offset": 0, "size": ubo.size}}
            ],
        )
        render_pass.set_pipeline(pipeline)
        render_pass.set_bind_group(0, group0)
        render_pass.set_bind_group(1, bind)
        render_pass.set_vertex_buffer(0, vbo)
        count = int(data.shape[0])
        render_pass.draw(count, 1, 0, 0)
        self.stats.draw("chrome", 1, count)
        self.stats.count("chrome_quads", count // 6)
        self.stats.count("chrome_bytes", int(data.nbytes))
        keep = [vbo, ubo_ui, ubo, bind, group0, texture, image_texture]
        self.__dict__[cache_name] = (
            vertices, (self.width, self.height, self._ui_atlas_size), texture, keep, count
        )
        self.__dict__["_ui_groups"] = (group0, bind, keep)
        return list(keep)

    def _label3d_pipeline(self):
        """emtk's ``ui.wgsl`` with ``label3d.wgsl``'s vertex stage, depth-tested."""
        hit = self.__dict__.get("_label3d")
        if hit is not None:
            return hit
        wgpu = self._wgpu
        self._build_ui_pipeline()
        module = self.device.create_shader_module(
            code=load_wgsl("ui.wgsl") + "\n" + (WGSL_DIR / "label3d.wgsl").read_text(encoding="utf-8"))
        stride = 4 * (UI_FLOATS_PER_VERTEX + 1)
        blend = {
            "color": {"src_factor": wgpu.BlendFactor.one,
                      "dst_factor": wgpu.BlendFactor.one_minus_src_alpha,
                      "operation": wgpu.BlendOperation.add},
            "alpha": {"src_factor": wgpu.BlendFactor.one,
                      "dst_factor": wgpu.BlendFactor.one_minus_src_alpha,
                      "operation": wgpu.BlendOperation.add},
        }
        pipeline = self.device.create_render_pipeline(
            layout=self.device.create_pipeline_layout(
                bind_group_layouts=[self._static_bind_layout, self._ui_layout]),
            vertex={"module": module, "entry_point": "vs_label3d", "buffers": [{
                "array_stride": stride, "step_mode": "vertex", "attributes": [
                    {"format": "float32x2", "offset": 0, "shader_location": 0},
                    {"format": "float32x2", "offset": 8, "shader_location": 1},
                    {"format": "float32x4", "offset": 16, "shader_location": 2},
                    {"format": "float32x4", "offset": 32, "shader_location": 3},
                    {"format": "float32", "offset": 48, "shader_location": 4},
                ]}]},
            depth_stencil={
                "format": wgpu.TextureFormat.depth24plus,
                "depth_write_enabled": False,
                "depth_compare": (wgpu.CompareFunction.greater_equal if CHIMOL_REVERSED_Z
                                  else wgpu.CompareFunction.less_equal),
            },
            fragment={"module": module, "entry_point": "fs_ui",
                      "targets": [{"format": self.format, "blend": blend}]},
            primitive={"topology": wgpu.PrimitiveTopology.triangle_list},
        )
        self.__dict__["_label3d"] = pipeline
        return pipeline

    def _draw_labels3d(self, encoder, target_view, depth_tex, vertices, depths) -> list:
        """3-D labels hidden where the scene is in front of their anchor (``label_occlusion``)."""
        wgpu = self._wgpu
        pipeline = self._label3d_pipeline()
        groups = self.__dict__.get("_ui_groups")
        if groups is None:
            return []
        group0, bind, keep = groups
        data = np.empty((len(vertices), UI_FLOATS_PER_VERTEX + 1), dtype=np.float32)
        data[:, :UI_FLOATS_PER_VERTEX] = vertices
        data[:, UI_FLOATS_PER_VERTEX] = depths
        vbo = self.device.create_buffer_with_data(data=data, usage=wgpu.BufferUsage.VERTEX)
        rp = encoder.begin_render_pass(
            color_attachments=[{"view": target_view, "load_op": wgpu.LoadOp.load,
                                "store_op": wgpu.StoreOp.store}],
            depth_stencil_attachment={"view": depth_tex.create_view(),
                                      "depth_load_op": wgpu.LoadOp.load,
                                      "depth_store_op": wgpu.StoreOp.store})
        rp.set_pipeline(pipeline)
        rp.set_bind_group(0, group0)
        rp.set_bind_group(1, bind)
        rp.set_vertex_buffer(0, vbo)
        rp.draw(len(data), 1, 0, 0)
        rp.end()
        self.stats.count("labels3d_occluded_pass", 1)
        return [vbo, *keep]

    def _figure_frame(self, figure_spec, labels, label_style, *, mvp, view, proj,
                      viewport, distance: float, anchor=None) -> None:
        """Lay out this frame's figure overlays and 3-D labels.

        Kept on the renderer for `_finish_frame`, which a converged temporal
        frame also reaches. ``viewport`` is the output viewport (target pixels).
        """
        self.__dict__["_figure_draw"] = None
        style = dict(label_style or {})
        ratio = float(style.get("scale", 1.0) or 1.0)
        export = self.__dict__.get("_export_frame")
        vx, vy, vw, vh = viewport
        scale = ratio
        offset = (0.0, 0.0)
        full_w, full_h = vw, vh
        reference = float(style.get("reference_height", 0.0) or 0.0)
        if export is not None:
            full_w, full_h = export["tile"][2], export["tile"][3]
            offset = (export["tile"][0], export["tile"][1])
            if reference > 0:
                scale = ratio * full_h / reference
        figure_vertices = None
        if not figure.is_empty(figure_spec):
            # One model unit at the centre of rotation, in target pixels. An
            # export tile's projection is the whole image's scaled by the
            # window the tile shows, so measured against the tile's own height
            # it gives the whole image's pixels.
            if orthographic_projection(proj):
                px_per_unit = float(proj[1, 1]) * 0.5 * vh
            else:
                px_per_unit = float(proj[1, 1]) * 0.5 * vh / max(float(distance), 1e-6)
            key = (repr(figure_spec), full_w, full_h, round(scale, 6), offset,
                   round(px_per_unit, 6))
            cached = self.__dict__.get("_figure_cache")
            if cached is not None and cached[0] == key:
                figure_vertices = cached[1]
            else:
                figure_vertices = figure.figure_quads(
                    figure_spec, full_w, full_h, scale=scale, px_per_unit=px_per_unit,
                    offset=offset)
                if figure_vertices is not None:
                    figure_vertices[:, 0] += vx
                    figure_vertices[:, 1] += vy
                self.__dict__["_figure_cache"] = (key, figure_vertices)
        label_vertices = label_depths = None
        if labels:
            tolerance = float(style.get("tolerance", 3.5))
            m = np.asarray(mvp, dtype=np.float64)
            v = np.asarray(view, dtype=np.float64)
            P = np.asarray(proj, dtype=np.float64)

            origin = np.zeros(3) if anchor is None else np.asarray(anchor, np.float64)

            def project(points):
                # Label positions are in the camera target's space; the
                # matrices are built for geometry relative to the anchor.
                pts = np.c_[np.asarray(points, np.float64) - origin, np.ones(len(points))]
                clip = pts @ m.T
                w = clip[:, 3]
                ok = w > 1e-6
                ndc = clip[:, :3] / np.where(ok, w, 1.0)[:, None]
                xs = vx + (ndc[:, 0] * 0.5 + 0.5) * vw
                ys = vy + (0.5 - ndc[:, 1] * 0.5) * vh
                # The anchor nudged towards the eye: a label on its own atom's
                # front is not hidden by that atom.
                eye = pts @ v.T
                toward = -eye[:, :3]
                if orthographic_projection(P):
                    toward = np.tile([0.0, 0.0, 1.0], (len(points), 1))
                toward /= np.maximum(np.linalg.norm(toward, axis=1, keepdims=True), 1e-12)
                near = eye[:, :3] + toward * tolerance
                cn = np.c_[near, np.ones(len(points))] @ P.T
                depth = cn[:, 2] / np.where(np.abs(cn[:, 3]) > 1e-9, cn[:, 3], 1.0)
                return xs, ys, depth, ok

            label_vertices, label_depths = figure.label_quads(
                labels, project, size=float(style.get("size", 14.0)), scale=scale)
        if figure_vertices is not None or label_vertices is not None:
            self.__dict__["_figure_draw"] = (
                figure_vertices, label_vertices, label_depths,
                bool(style.get("occlusion", False)))

    def _build_silhouette_pipeline(self):
        """Build the depth-outline pipeline, once, on first use."""
        wgpu = self._wgpu
        if self._silhouette_pipeline is not None:
            return self._silhouette_pipeline

        self._silhouette_uniform_layout = self.device.create_bind_group_layout(
            entries=[
                {
                    "binding": 0,
                    "visibility": wgpu.ShaderStage.FRAGMENT,
                    "buffer": {"type": wgpu.BufferBindingType.uniform},
                }
            ]
        )
        self._silhouette_depth_layout = self.device.create_bind_group_layout(
            entries=[
                {
                    "binding": 0,
                    "visibility": wgpu.ShaderStage.FRAGMENT,
                    # A depth texture, not a colour one: sampling it as `float`
                    # is a validation error, and the message names the binding
                    # rather than the format.
                    "texture": {"sample_type": wgpu.TextureSampleType.depth},
                },
                {
                    "binding": 1,
                    "visibility": wgpu.ShaderStage.FRAGMENT,
                    "sampler": {"type": wgpu.SamplerBindingType.non_filtering},
                },
            ]
        )
        module = self.device.create_shader_module(code=load_wgsl("silhouette.wgsl"))
        self._silhouette_pipeline = self.device.create_render_pipeline(
            layout=self.device.create_pipeline_layout(
                bind_group_layouts=[
                    self._silhouette_uniform_layout,
                    self._silhouette_depth_layout,
                ]
            ),
            vertex={"module": module, "entry_point": "vs_outline", "buffers": []},
            fragment={
                "module": module,
                "entry_point": "fs_outline",
                "targets": [
                    {
                        "format": self.format,
                        "blend": {
                            "color": {
                                "src_factor": wgpu.BlendFactor.src_alpha,
                                "dst_factor": wgpu.BlendFactor.one_minus_src_alpha,
                                "operation": wgpu.BlendOperation.add,
                            },
                            "alpha": {
                                "src_factor": wgpu.BlendFactor.one,
                                "dst_factor": wgpu.BlendFactor.one_minus_src_alpha,
                                "operation": wgpu.BlendOperation.add,
                            },
                        },
                    }
                ],
            },
            primitive={"topology": wgpu.PrimitiveTopology.triangle_list},
        )
        self._silhouette_sampler = self.device.create_sampler(
            mag_filter=wgpu.FilterMode.nearest, min_filter=wgpu.FilterMode.nearest
        )
        return self._silhouette_pipeline

    @staticmethod
    def _silhouette_params(state, config: Optional[dict]) -> Optional[dict]:
        """Resolve the outline settings, or ``None`` when it is switched off.

        ``None`` reads the live ``silhouette`` display-config section, which is
        the same store ``set silhouette, on`` writes and the OpenGL post-pass
        reads -- one store, read where it is used, is what makes the setting
        mean something rather than being accepted and inert.
        """
        if config is None:
            from ..core.settings.config import _DISPLAY_CONFIG

            section = _DISPLAY_CONFIG.get("silhouette")
            config = section if isinstance(section, dict) else {}
        if not bool(config.get("enabled", False)):
            return None
        near, far = max(float(state.near), 1e-6), max(float(state.far), 1e-5)
        return {
            "depth_jump": float(config.get("depth_jump", 0.03)),
            # The near/far ratio is what linearises the depth comparison, so
            # `depth_jump` stays a fraction of the scene at every distance.
            "near_far": near / far,
            "thickness": float(config.get("thickness", 1.0)),
            "color": tuple(
                float(c) for c in config.get("color", [0.0, 0.0, 0.0, 1.0])
            ),
        }

    def _draw_silhouette(self, render_pass, depth_texture, params: dict,
                         size: Optional[tuple] = None) -> list:
        """Draw the depth outline; returns the resources to keep alive.

        ``size`` is the depth buffer's own ``(width, height)``, which is not
        the surface's when the scene was drawn at a reduced
        :attr:`render_scale`: the texel step has to be one texel of the
        *texture being sampled*, or the outline thins by the scale factor.
        """
        wgpu = self._wgpu
        pipeline = self._build_silhouette_pipeline()
        dw, dh = (self.width, self.height) if size is None else size
        # The depth texture is the surface's size; the frame used its top-left
        # `size`. One texel is one texel of the texture, and the
        # outline's uv is scaled into the drawn rectangle.
        tw, th = self.width, self.height
        data = np.array(
            [
                params["depth_jump"], params["near_far"], params["thickness"], 0.0,
                *params["color"],
                1.0 / max(tw, 1), 1.0 / max(th, 1),
                dw / max(tw, 1), dh / max(th, 1),
            ],
            dtype=np.float32,
        )
        ubo = self.device.create_buffer_with_data(
            data=data, usage=wgpu.BufferUsage.UNIFORM
        )
        uniforms = self.device.create_bind_group(
            layout=self._silhouette_uniform_layout,
            entries=[
                {"binding": 0, "resource": {"buffer": ubo, "offset": 0, "size": ubo.size}}
            ],
        )
        depth = self.device.create_bind_group(
            layout=self._silhouette_depth_layout,
            entries=[
                {"binding": 0, "resource": depth_texture.create_view()},
                {"binding": 1, "resource": self._silhouette_sampler},
            ],
        )
        render_pass.set_pipeline(pipeline)
        render_pass.set_bind_group(0, uniforms)
        render_pass.set_bind_group(1, depth)
        render_pass.draw(6, 1, 0, 0)
        return [ubo, uniforms, depth]

    def _gauss_field_view(self, encoder):
        """Return a cleared view of the offscreen field, allocating as needed.

        Parameters
        ----------
        encoder : wgpu.GPUCommandEncoder
            Unused, but taken so the call site reads as part of the frame.

        Returns
        -------
        wgpu.GPUTextureView
        """
        wgpu = self._wgpu
        scale = self.SPLAT_FIELD if self.CONTAINER_SPLAT else 1.0
        # An SMLM cloud asks for half resolution through the hint the frame
        # sets; see the call site for why that is free for this path.
        scale = min(scale, float(self.__dict__.pop("_gauss_field_hint", 1.0)))
        width = max(int(self.width * scale + 0.5), 1)
        height = max(int(self.height * scale + 0.5), 1)
        self.__dict__["_gauss_field_scale"] = (width / max(self.width, 1),
                                               height / max(self.height, 1))
        if self._gauss_target_size != (width, height):
            usage = (
                wgpu.TextureUsage.RENDER_ATTACHMENT
                | wgpu.TextureUsage.TEXTURE_BINDING
                # Readable, so the field can be inspected from a test rather
                # than inferred from the picture it resolves to.
                | wgpu.TextureUsage.COPY_SRC
            )
            self._gauss_target = self.device.create_texture(
                size=(width, height, 1),
                format=_GAUSS_FORMAT,
                usage=usage,
            )
            self._gauss_depth_target = self.device.create_texture(
                size=(width, height, 1),
                format=_GAUSS_DEPTH_FORMAT,
                usage=usage,
            )
            self._gauss_normal_target = self.device.create_texture(
                size=(width, height, 1),
                format=_GAUSS_NORMAL_FORMAT,
                usage=usage,
            )
            # **A real depth buffer for the field.** Additive accumulation has
            # no depth test, which is right for a density field and wrong for a
            # *surface*: without one the sum runs straight through the model and
            # picks up the far wall as well as the near, so the density-weighted
            # mean depth lands inside the object rather than on it. On a sphere
            # shell that reconstructs a filled ball, and its gradient points the
            # wrong way -- measured, camera-lit, centre 132 and rim 175 where
            # the sphere path gives 198 and 135. A front-depth prepass writes
            # this, and the accumulation then only takes what is at the front.
            self._gauss_front_depth = self.device.create_texture(
                size=(width, height, 1),
                format=wgpu.TextureFormat.depth24plus,
                usage=wgpu.TextureUsage.RENDER_ATTACHMENT,
            )
            self._gauss_target_size = (width, height)
            self._field_contents = None
        return (
            self._gauss_target.create_view(),
            self._gauss_depth_target.create_view(),
            self._gauss_normal_target.create_view(),
        )

    #: Where the splat pass's uniform slots start, past anything the scene and
    #: the container draw will use in the same frame.
    SPLAT_SLOT_BASE = 1 << 16

    def _accumulate_gauss(self, encoder, field_view, objects, uniforms, *,
                          container=None, **splat_args) -> list:  # noqa: D401
        """Splat every Gaussian object into the offscreen field.

        A field that would come out as the one of the last frame -- same camera, light, section
        and knobs (all in ``uniforms``), same objects, same chunks at the same weights -- is kept:
        ``field_kept`` is then true, ``fields_kept`` counts it, and nothing is drawn.

        Parameters
        ----------
        encoder : wgpu.GPUCommandEncoder
        field_view : wgpu.GPUTextureView
            The accumulation target, cleared by this pass.
        objects : list
            ``(PackedObject, kind)`` pairs whose kind is ``"gauss"``.
        uniforms : bytes
            The shared uniform block for this frame.

        Returns
        -------
        list
            Resources that must outlive the pass.
        """
        wgpu = self._wgpu
        data = (container is not None
                and str(container.index.meta.get("profile", "")) == "smlm")
        cut = None
        if container is not None:
            cut = self._splat_cut(container, **{
                name: value for name, value in splat_args.items() if name != "uniform_template"})
        contents = (
            self._gauss_target_size, bytes(uniforms),
            tuple(self._geometry_signature(obj.geometry, "impostor") for obj, _kind in objects),
            None if container is None else (
                id(container), self._container_key(container), bool(self.SPLAT_PREPASS),
                np.asarray(splat_args["scene_anchor"], dtype=np.float64).tobytes(),
                cut[0].tobytes(), np.asarray(cut[1]).tobytes(),
                tuple(sorted((at, tuple(runs)) for at, runs in cut[2].items()))))
        self.field_kept = contents == self._field_contents
        if self.field_kept:
            self.fields_kept += 1
            return []
        # Noted once the frame is submitted: a frame that fails leaves no field behind.
        self._field_contents, self._field_pending = None, contents
        splat, _resolve = self._build_gauss_pipelines()
        ubo = self.device.create_buffer_with_data(
            data=uniforms, usage=wgpu.BufferUsage.UNIFORM
        )
        group0 = self.device.create_bind_group(
            layout=self._bind_layout,
            entries=[
                {"binding": 0, "resource": {"buffer": ubo, "offset": 0, "size": ubo.size}}
            ],
        )
        keep = [ubo, group0]
        colour_view, depth_view, normal_view = field_view
        attachments = [
            {
                "view": colour_view,
                "load_op": wgpu.LoadOp.clear,
                "store_op": wgpu.StoreOp.store,
                "clear_value": (0.0, 0.0, 0.0, 0.0),
            },
            {
                "view": depth_view,
                "load_op": wgpu.LoadOp.clear,
                "store_op": wgpu.StoreOp.store,
                "clear_value": (0.0, 0.0, 0.0, 0.0),
            },
            {
                "view": normal_view,
                "load_op": wgpu.LoadOp.clear,
                "store_op": wgpu.StoreOp.store,
                "clear_value": (0.0, 0.0, 0.0, 0.0),
            },
        ]
        # The pass always carries the depth buffer, and every pipeline in it
        # always declares one -- an attachment a pipeline does not mention is
        # not a warning here, it is a `set_pipeline` error. Scene Gaussians
        # declare it and ignore it (`always`, no write): they *are* a density
        # field and integrating through them is the point. The container wants
        # a surface, so it writes the front first and then tests against it.
        rp = encoder.begin_render_pass(
            color_attachments=attachments,
            depth_stencil_attachment={
                "view": self._gauss_front_depth.create_view(),
                "depth_clear_value": 0.0 if CHIMOL_REVERSED_Z else 1.0,
                "depth_load_op": wgpu.LoadOp.clear,
                "depth_store_op": wgpu.StoreOp.store,
            },
        )
        rp.set_pipeline(splat)
        rp.set_bind_group(0, group0, [0])
        for obj, _kind in objects:
            geom = obj.geometry
            if not geom.vertex_count:
                continue
            vbo = self._vertex_buffer(geom, "impostor")
            keep.append(vbo)
            rp.set_vertex_buffer(0, vbo)
            rp.draw(6, geom.vertex_count, 0, 0)
        if container is not None:
            # Twice: the front surface into the depth buffer, then the field
            # against it. Without the first, the sum runs through the model and
            # the far wall lands in it -- which inverts the reconstructed
            # surface, not merely dims it. An SMLM cloud skips both: it is not
            # a surface, and its brightness is the depth integral itself.
            draws, resources = self._splat_plan(
                container, cut, data=data, scene_anchor=splat_args["scene_anchor"],
                uniform_template=splat_args["uniform_template"])
            keep.extend(resources)
            if self.SPLAT_PREPASS and not data:
                self._splat_draw(rp, draws, prepass=True)
            self._splat_draw(rp, draws)
        rp.end()
        return keep

    @staticmethod
    def _container_key(container) -> str:
        """Name, time and size of the container's file: what its rows are kept under."""
        try:
            stamp = container.index.path.stat()
            return f"{container.index.path}:{stamp.st_mtime_ns}:{stamp.st_size}"
        except OSError:
            return str(container.index.path)

    def _splat_cut(self, container, *, scene_anchor, mvp, view, proj_scale,
                   occluders=None, occluder_mvp=None, section=None) -> tuple:
        """Which chunks the container gives to the field: ``(chosen, share, runs)``.

        The level ladder is unchanged -- the same traversal, the same cut --
        and only the *representation* differs: every chunk becomes Gaussians
        summed into the field rather than spheres competing for the pixel.
        That is what makes the handover seamless, because a parent at weight w
        and its children at 1-w add to one region's worth of density in any
        order.
        """
        from .chm import ROW_GAUSS  # noqa: PLC0415
        from .stream import chunk_bead_pixels, min_pyramid  # noqa: PLC0415

        table = container.scene_table
        # Everything the sphere path does before it draws, because it is the
        # same question: the traversal prunes what last frame's depth buries,
        # a section drops the chunks wholly on its far side, and what is left
        # is sliced so a chunk that is mostly hidden draws only the runs that
        # are not. Without these the splat path drew the entire cut every
        # frame -- twenty times the rows on a mid-range view, which is where
        # its frame rate went.
        occlusion = None
        if occluders is not None and self.CHUNK_OCCLUDE:
            witness = self.__dict__.get("_chunk_last_ids")
            slack = (
                float("inf") if witness is None or not len(witness)
                else _tile_motion(table, witness, occluder_mvp, mvp,
                                  scene_anchor, occluders.shape)
            )
            if slack <= self.CHUNK_OCCLUDE_MAX_SLACK:
                occlusion = (min_pyramid(occluders), occluder_mvp,
                             1 + int(np.ceil(slack)))
        chosen = container.select(mvp, view, proj_scale=proj_scale,
                                  anchor=scene_anchor, occlusion=occlusion)
        nothing = np.zeros(0, dtype=np.int64), np.zeros(0), {}
        if not len(chosen):
            return nothing
        weight = container.weight
        share = (weight[:, 0] if getattr(weight, "ndim", 1) == 2
                 else np.ones(len(chosen)))

        planes = _section_planes(section)
        if planes:
            extent = np.asarray(table["bounds"][chosen], dtype=np.float64)
            centre = (extent[:, :3] + extent[:, 3:]) * 0.5
            half = (extent[:, 3:] - extent[:, :3]) * 0.5
            visible = np.ones(len(chosen), dtype=bool)
            for entry in planes:
                plane = np.asarray(entry, dtype=np.float64)
                norm = float(np.linalg.norm(plane[:3]))
                if norm <= 1e-12:
                    continue
                plane = plane / norm
                reach = half @ np.abs(plane[:3])
                visible &= (centre @ plane[:3] + plane[3] + reach) >= 0.0
            chosen, share = chosen[visible], np.asarray(share)[visible]
            if not len(chosen):
                return nothing

        bead_px = chunk_bead_pixels(table, chosen, view, proj_scale, scene_anchor)
        runs_for = self._subchunk_runs(
            container, chosen, bead_px, table["kind"][chosen] == ROW_GAUSS,
            mvp=mvp, view=view, scene_anchor=scene_anchor, occlusion=occlusion)
        self._chunk_last_count = len(chosen)
        self._chunk_last_ids = chosen
        return np.asarray(chosen), np.asarray(share), runs_for

    def _splat_plan(self, container, cut, *, scene_anchor, uniform_template,
                    data: bool = False) -> tuple:
        """The draws of one cut, built once and drawn twice.

        Returns ``(draws, keep)``. The front-depth prepass has to
        finish for *every* chunk before the first accumulating fragment, so the
        two are separate passes over the same list, and doing the
        per-chunk uniform packing twice would be doing the frame's CPU work
        twice for no difference in what is drawn.

        Coarse levels are already anisotropic Gaussians in the file; they are
        drawn here as isotropic ones of their mean extent, which is what the
        12-byte row can say. Fidelity there is the unified-row work, not this.
        """
        from .chm import ROW_GAUSS  # noqa: PLC0415

        table = container.scene_table
        chosen, share, runs_for = cut
        keep: list = []
        draws: list = []
        key0 = self._container_key(container)
        for position, chunk_id in enumerate(chosen):
            chunk_id = int(chunk_id)
            count = int(table["count"][chunk_id])
            if count <= 0:
                continue
            runs = runs_for.get(position)
            if runs is None:
                runs = ((0, count),)
            elif not runs:
                continue
            # **Both row kinds, each on its own pipeline.** A cut through the
            # level tree names coarse chunks wherever a region is small on
            # screen, and the finer ones beneath them are then not in the cut;
            # skipping the coarse ones left those regions undrawn -- black holes
            # through the model.
            gauss = int(table["kind"][chunk_id]) == ROW_GAUSS
            block = uniform_template.copy()
            anchor = (np.asarray(table["anchor"][chunk_id], dtype=np.float64)
                      - np.asarray(scene_anchor, dtype=np.float64))
            block[self.UNIFORM_MESH_ANCHOR:self.UNIFORM_MESH_ANCHOR + 3] = anchor
            block[self.UNIFORM_MESH_ANCHOR + 3] = float(table["pos_scale"][chunk_id])
            block[self.UNIFORM_CHUNK_RANGE] = float(table["r_min"][chunk_id])
            block[self.UNIFORM_CHUNK_RANGE + 1] = (
                float(table["r_max"][chunk_id]) - float(table["r_min"][chunk_id]))
            block[self.UNIFORM_CHUNK_RANGE + 2] = float(share[position])
            rot = np.asarray(table["rot"][chunk_id], dtype=np.float32).ravel()
            base = self.UNIFORM_CHUNK_ROT
            for row_index in range(3):
                block[base + row_index * 4:base + row_index * 4 + 3] = \
                    rot[row_index * 3:row_index * 3 + 3]
            buffer, bind = self._uniform_slot(self._splat_slot(), block)
            keep.append(buffer)
            vbo = self._chunk_vbo(
                (key0, int(table["offset"][chunk_id])),
                lambda cid=chunk_id: container.rows(cid))
            # Leaves take the EWA path, parent levels the anisotropic one.
            leaf = data and int(table["level"][chunk_id]) == 0
            draws.append((gauss or data, data, leaf, bind, vbo, runs))
        return draws, keep

    def _splat_draw(self, rp, draws, *, prepass: bool = False) -> None:
        """Issue one pass over a plan: the front depth, or the field itself."""
        current = None
        for gauss, data, leaf, bind, vbo, runs in draws:
            key = (gauss, prepass, data, leaf)
            if key != current:
                rp.set_pipeline(self._chunk_splat_pipeline(
                    gauss, prepass, data, leaf))
                current = key
            rp.set_bind_group(0, bind[0], [bind[1]])
            rp.set_vertex_buffer(0, vbo)
            for first, span in runs:
                rp.draw(6, span, 0, first)

    def _splat_slot(self) -> int:
        """A uniform slot for the splat pass, counted separately.

        The accumulation runs in its own render pass, before the scene's, so
        its slots must not collide with the ones `_draw_container` hands out in
        that other pass -- a slot is one buffer, and two draws that share it in
        one frame see whichever was written last.
        """
        used = self.__dict__.get("_splat_slots", 0)
        self.__dict__["_splat_slots"] = used + 1
        return self.SPLAT_SLOT_BASE + used

    def _field_max(self, encoder, field_view) -> tuple:
        """Reduce the field's density maximum to a 1x1 texture, on the GPU.

        The data resolve normalises its saturation scale against this (see
        `gauss_max.wgsl`): no readback, no sync, and the picture keeps its
        dynamic range at every zoom. Returns ``(view, keep_alive)``.
        """
        wgpu = self._wgpu
        cached = self.__dict__.get("_field_max_state")
        if cached is None:
            texture = self.device.create_texture(
                size=(1, 1), format="r16float",
                usage=(wgpu.TextureUsage.RENDER_ATTACHMENT
                       | wgpu.TextureUsage.TEXTURE_BINDING
                       # Readable so a test can ask what the auto-contrast
                       # reference was, rather than inferring it.
                       | wgpu.TextureUsage.COPY_SRC),
            )
            module = self.device.create_shader_module(
                code=load_wgsl("gauss_max.wgsl"))
            layout = self.device.create_bind_group_layout(entries=[
                {"binding": 0, "visibility": wgpu.ShaderStage.FRAGMENT,
                 "texture": {"sample_type": "float"}},
                {"binding": 1, "visibility": wgpu.ShaderStage.FRAGMENT,
                 "sampler": {"type": "filtering"}},
            ])
            pipeline = self.device.create_render_pipeline(
                layout=self.device.create_pipeline_layout(
                    bind_group_layouts=[layout]),
                vertex={"module": module, "entry_point": "vs_main",
                        "buffers": []},
                fragment={"module": module, "entry_point": "fs_main",
                          "targets": [
                              {"format": "r16float"}]},
                primitive={"topology": wgpu.PrimitiveTopology.triangle_list},
            )
            cached = (texture, layout, pipeline)
            self.__dict__["_field_max_state"] = cached
        texture, layout, pipeline = cached
        if self.field_kept:
            return texture.create_view(), []
        group = self.device.create_bind_group(
            layout=layout,
            entries=[
                {"binding": 0, "resource": field_view[0]},
                {"binding": 1, "resource": self._gauss_sampler
                 if self._gauss_sampler is not None
                 else self.device.create_sampler(
                     mag_filter=wgpu.FilterMode.linear,
                     min_filter=wgpu.FilterMode.linear)},
            ])
        rp = encoder.begin_render_pass(color_attachments=[{
            "view": texture.create_view(),
            "load_op": wgpu.LoadOp.clear, "store_op": wgpu.StoreOp.store,
            "clear_value": (0.0, 0.0, 0.0, 0.0)}])
        rp.set_pipeline(pipeline)
        rp.set_bind_group(0, group)
        rp.draw(3, 1, 0, 0)
        rp.end()
        return texture.create_view(), [group]

    def _resolve_gauss(self, render_pass, field_view, uniforms,
                       smlm: bool = False, max_view=None) -> list:
        """Shade the accumulated field into the frame, one fullscreen triangle.

        The surface resolve cuts at the iso level and lights what survives; the
        SMLM resolve tonemaps the density itself (picasso's picture), and
        writes no depth -- a cloud has no surface to place in the z-buffer.
        """
        wgpu = self._wgpu
        _splat, resolve = self._build_gauss_pipelines()
        if smlm:
            resolve = self.__dict__.get("_smlm_resolve")
            if resolve is None:
                module = self.device.create_shader_module(
                    code=load_wgsl("gauss_resolve.wgsl"))
                # Group 2: the field's reduced maximum (`gauss_max.wgsl`),
                # the resolve's auto-contrast reference.
                if self.__dict__.get("_smlm_max_layout") is None:
                    self.__dict__["_smlm_max_layout"] = \
                        self.device.create_bind_group_layout(entries=[
                            {"binding": 0,
                             "visibility": wgpu.ShaderStage.FRAGMENT,
                             "texture": {"sample_type": "float"}}])
                resolve = self.device.create_render_pipeline(
                    layout=self.device.create_pipeline_layout(
                        bind_group_layouts=[self._bind_layout,
                                            self._gauss_layout,
                                            self.__dict__["_smlm_max_layout"]]),
                    vertex={"module": module, "entry_point": "vs_main",
                            "buffers": []},
                    depth_stencil={
                        "format": wgpu.TextureFormat.depth24plus,
                        "depth_write_enabled": False,
                        "depth_compare": wgpu.CompareFunction.always,
                    },
                    fragment={"module": module, "entry_point": "fs_smlm",
                              "targets": [{
                                  "format": self.format,
                                  "blend": {
                                      "color": {
                                          "src_factor": wgpu.BlendFactor.src_alpha,
                                          "dst_factor": wgpu.BlendFactor.one_minus_src_alpha,
                                          "operation": wgpu.BlendOperation.add,
                                      },
                                      "alpha": {
                                          "src_factor": wgpu.BlendFactor.one,
                                          "dst_factor": wgpu.BlendFactor.one_minus_src_alpha,
                                          "operation": wgpu.BlendOperation.add,
                                      },
                                  },
                              }]},
                    primitive={
                        "topology": wgpu.PrimitiveTopology.triangle_list},
                )
                self.__dict__["_smlm_resolve"] = resolve
        ubo = self.device.create_buffer_with_data(
            data=uniforms, usage=wgpu.BufferUsage.UNIFORM
        )
        group0 = self.device.create_bind_group(
            layout=self._bind_layout,
            entries=[
                {"binding": 0, "resource": {"buffer": ubo, "offset": 0, "size": ubo.size}}
            ],
        )
        colour_view, depth_view, normal_view = field_view
        group1 = self.device.create_bind_group(
            layout=self._gauss_layout,
            entries=[
                {"binding": 0, "resource": colour_view},
                {"binding": 1, "resource": self._gauss_sampler},
                {"binding": 2, "resource": depth_view},
                {"binding": 3, "resource": normal_view},
            ],
        )
        render_pass.set_pipeline(resolve)
        render_pass.set_bind_group(0, group0, [0])
        render_pass.set_bind_group(1, group1)
        keep = [ubo, group0, group1]
        if smlm and max_view is not None:
            group2 = self.device.create_bind_group(
                layout=self.__dict__["_smlm_max_layout"],
                entries=[{"binding": 0, "resource": max_view}])
            render_pass.set_bind_group(2, group2)
            keep.append(group2)
        render_pass.draw(3, 1, 0, 0)
        return keep

    def _draw_overlay(self, render_pass, overlay: np.ndarray) -> list:
        """Composite the chrome image; returns the resources to keep alive."""
        wgpu = self._wgpu
        pipeline = self._build_overlay_pipeline()
        texture = self.upload_overlay(overlay)
        bind = self.device.create_bind_group(
            layout=self._overlay_layout,
            entries=[
                {"binding": 0, "resource": texture.create_view()},
                {"binding": 1, "resource": self._overlay_sampler},
            ],
        )
        # The chrome ignores the uniform block, but group 0 is declared by the
        # shared prelude every shader carries, so it must still be bound.
        ubo = self.device.create_buffer_with_data(
            data=np.zeros(self.UNIFORM_FLOATS, dtype=np.float32),
            usage=wgpu.BufferUsage.UNIFORM,
        )
        group0 = self.device.create_bind_group(
            layout=self._static_bind_layout,
            entries=[
                {"binding": 0, "resource": {"buffer": ubo, "offset": 0, "size": ubo.size}}
            ],
        )
        render_pass.set_pipeline(pipeline)
        render_pass.set_bind_group(0, group0)
        render_pass.set_bind_group(1, bind)
        render_pass.draw(6, 1, 0, 0)
        return [texture, bind, ubo, group0]

    # -- occlusion: the hierarchical depth buffer ---------------------------

    #: Tile grid the depth buffer reduces to. 128 columns keeps the readback's
    #: row pitch (512 B) a multiple of the 256-byte copy alignment at every
    #: window size, and 128x72 tiles is fine enough to cull usefully while
    #: staying small enough (36 KB) that reading it back is free.
    HIZ_GRID = (128, 72)

    #: How many frames a tile grid may go on being used after it was captured.
    #: The readback never waits, so on a frame where the mapping has not landed
    #: the cull reuses the last one -- fine for a frame or two, and past that
    #: the camera has moved far enough that the depth is a guess rather than a
    #: prediction. Mol*'s Hi-Z draws the same line at ten.
    HIZ_MAX_LAG = 8

    #: Do not reduce the depth buffer at all for a cut this small. The whole
    #: model seen from outside is a couple of dozen stand-ins and nothing
    #: occludes anything; the reduction would be most of the frame it saves
    #: nothing on (measured: 9 ms became 15 with it running unconditionally).
    HIZ_MIN_CHUNKS = 48

    #: Capturing the depth **every other frame** was tried and reverted. The
    #: reduction reads the whole depth buffer and costs 7.6 ms at 300 A in a
    #: benchmark that syncs every frame -- but that sync is the only reason it
    #: is on the critical path. Pipelined, at 720p and at 1440p, halving the
    #: cadence changed nothing beyond noise. Added staleness for an
    #: unmeasurable gain is a bad trade, and the measurement that suggested
    #: otherwise was an artefact of the instrument.


    def _hiz_pipeline(self):
        """Build the depth-reduction pipeline and its buffers, once."""
        if self.__dict__.get("_hiz") is not None:
            return self._hiz
        wgpu = self._wgpu
        gw, gh = self.HIZ_GRID
        layout = self.device.create_bind_group_layout(
            entries=[
                {
                    "binding": 0,
                    "visibility": wgpu.ShaderStage.COMPUTE,
                    "texture": {
                        "sample_type": wgpu.TextureSampleType.depth,
                        "view_dimension": "2d",
                    },
                },
                {
                    "binding": 1,
                    "visibility": wgpu.ShaderStage.COMPUTE,
                    "buffer": {"type": wgpu.BufferBindingType.storage},
                },
                {
                    "binding": 2,
                    "visibility": wgpu.ShaderStage.COMPUTE,
                    "buffer": {"type": wgpu.BufferBindingType.uniform},
                },
            ]
        )
        # Read raw: the shared prelude declares the render pipelines' uniform
        # block at group 0, which this layout has no room for.
        source = (WGSL_DIR / "hiz.wgsl").read_text(encoding="utf-8")
        module = self.device.create_shader_module(code=source)
        pipeline = self.device.create_compute_pipeline(
            layout=self.device.create_pipeline_layout(bind_group_layouts=[layout]),
            compute={"module": module, "entry_point": "cs_hiz"},
        )
        tiles = self.device.create_buffer(
            size=gw * gh * 4,
            usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC,
        )
        # Two staging buffers, not one. A mapped buffer cannot be copied into,
        # so a single one would force the copy to wait for the map -- which is
        # the stall this arrangement exists to avoid. One is being filled while
        # the other is being read.
        slots = [
            {
                "buffer": self.device.create_buffer(
                    size=gw * gh * 4,
                    usage=wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.MAP_READ,
                ),
                "state": "free", "mvp": None, "promise": None,
            }
            for _ in range(2)
        ]
        config = self.device.create_buffer(
            size=16,
            usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST,
        )
        self._hiz = {
            "layout": layout, "pipeline": pipeline, "tiles": tiles,
            "slots": slots, "config": config, "bind": None, "for": None,
            "data": None, "mvp": None, "age": 0,
        }
        return self._hiz

    def _hiz_capture(self, encoder, depth_view, size, mvp) -> None:
        """Reduce this frame's depth to the tile grid and stage it for readback.

        Encoded after the scene pass into the same command buffer, so it costs
        no extra submit and reads the depth while it is still hot.
        """
        state = self._hiz_pipeline()
        gw, gh = self.HIZ_GRID
        if state["for"] != (id(depth_view), size):
            state["bind"] = self.device.create_bind_group(
                layout=state["layout"],
                entries=[
                    {"binding": 0, "resource": depth_view},
                    {"binding": 1, "resource": {"buffer": state["tiles"], "offset": 0,
                                                "size": state["tiles"].size}},
                    {"binding": 2, "resource": {"buffer": state["config"], "offset": 0,
                                                "size": state["config"].size}},
                ],
            )
            state["for"] = (id(depth_view), size)
        self.device.queue.write_buffer(
            state["config"], 0,
            np.array([size[0], size[1], gw, gh], dtype=np.uint32).tobytes(),
        )
        slot = next((s for s in state["slots"] if s["state"] == "free"), None)
        if slot is None:
            # Both staging buffers are still in flight. Skipping the capture is
            # the right answer: the reduction would only overwrite a result
            # nothing has read yet, and the cull carries on with what it has.
            return
        cp = encoder.begin_compute_pass()
        cp.set_pipeline(state["pipeline"])
        cp.set_bind_group(0, state["bind"])
        cp.dispatch_workgroups(gw, gh, 1)
        cp.end()
        encoder.copy_buffer_to_buffer(
            state["tiles"], 0, slot["buffer"], 0, slot["buffer"].size
        )
        slot["state"] = "copying"
        slot["mvp"] = np.asarray(mvp, dtype=np.float64).copy()
        self._hiz_submitted = True

    def _hiz_arm(self) -> None:
        """Note that a staged copy is now in flight; see :meth:`_hiz_fetch`.

        Called straight after the submit that carries the copy.
        """
        state = self.__dict__.get("_hiz")
        if state is None:
            return
        for slot in state["slots"]:
            if slot["state"] == "copying":
                slot["promise"] = slot["buffer"].map_async(1)   # MapMode.READ
                slot["state"] = "submitted"

    def _hiz_fetch(self):
        """Last available tile depths and the matrix they were drawn with.

        Returns ``(tiles, mvp)`` -- ``tiles`` shaped ``(rows, columns)`` -- or
        ``(None, None)`` before the first one arrives.

        **Why this maps synchronously.** The obvious improvement is
        `map_async` plus a non-blocking poll, the way Mol*'s Hi-Z fences and
        polls with a zero timeout, and it was written that way first. It
        silently disabled every occlusion test in the renderer for hours:
        wgpu-py resolves a map promise only when the *consumer* awaits it, so
        `map_state` never left ``pending``, `_hiz_fetch` returned ``None``
        every frame, and the culling degraded to frustum-only while still
        looking like it worked. Nothing failed; the frame just quietly stopped
        culling.

        The blocking map is fine here because of the **two staging buffers**:
        this reads the slot filled by the *previous* frame, whose copy has had
        a whole frame to finish, while the current frame stages into the other
        one. The wait is for work that is already done.
        """
        state = self.__dict__.get("_hiz")
        if state is None:
            return None, None
        for slot in state["slots"]:
            if slot["state"] != "submitted":
                continue
            promise = slot.get("promise")
            # `_thread_event` is the Event wgpu-py's per-device poll thread
            # sets when the mapping has landed. It is private, so its absence
            # is handled rather than assumed: without it the read simply
            # blocks, which is correct and merely slower. Checking it is the
            # only non-blocking signal this binding offers -- `then()` needs a
            # running asyncio loop, and `map_state` stays `pending` until the
            # promise is resolved by its consumer, which is the trap that
            # silently disabled every occlusion test earlier today.
            ready = getattr(promise, "_thread_event", None)
            if ready is not None and not ready.is_set():
                continue                          # not yet; last frame's stands
            gw, gh = self.HIZ_GRID
            buffer = slot["buffer"]
            try:
                promise.sync_wait()               # already done; resolves now
                data = np.frombuffer(bytes(buffer.read_mapped()), dtype=np.float32)
                state["data"] = data.reshape(gh, gw).copy()
                state["mvp"] = slot["mvp"]
                state["age"] = 0
            finally:
                try:
                    buffer.unmap()
                except Exception:  # noqa: BLE001 - never mapped; nothing to undo
                    pass
                slot["promise"] = None
                slot["state"] = "free"
        if state["data"] is None:
            return None, None
        state["age"] += 1
        if state["age"] > self.HIZ_MAX_LAG:
            state["data"] = None
            return None, None
        return state["data"], state["mvp"]

    # -- dynamic resolution ------------------------------------------------
    #
    # See :attr:`render_scale`. The mechanism is here; the *policy* -- when to
    # drop the scale and when to restore it -- belongs to whoever is driving
    # the camera, because only they know the difference between a frame that
    # is slow and a frame that is mid-drag.

    def _scene_attachments(self, scale: float, offscreen: bool = False):
        """Colour and depth for the scene pass, at ``scale`` of the surface.

        Returns ``(width, height, colour_view, depth_texture, depth_view)``
        where ``colour_view`` is ``None`` at full scale -- the caller then
        draws straight into the surface, exactly as it did before dynamic
        resolution existed, and no blit happens at all.

        Both attachments are kept between frames and rebuilt only when the
        size changes. That matters more than it looks: a window-sized depth
        texture is 40 MB at 4K, and allocating (and zeroing) one per frame was
        costing a frame's whole budget on a Retina display.
        """
        wgpu = self._wgpu
        full = (self.width, self.height)
        scale = min(max(float(scale), 0.05), 1.0)
        if scale >= 0.999:
            width, height = full
        else:
            width = max(1, int(round(self.width * scale)))
            height = max(1, int(round(self.height * scale)))

        # PRD-128 WP7b: the targets are allocated once, at the surface's size,
        # and a reduced scale draws into their top-left sub-rectangle. A scale
        # change used to reallocate (and zero) both every time the controller
        # moved -- 40 MB of depth at 4K -- which is exactly when the frame is
        # already over budget.
        separate = (width, height) != full or offscreen
        cached = self.__dict__.get("_scene_target")
        if cached is None or cached[0] != (full, separate):
            depth_tex = self.device.create_texture(
                size=(full[0], full[1], 1),
                format=wgpu.TextureFormat.depth24plus,
                usage=(
                    wgpu.TextureUsage.RENDER_ATTACHMENT
                    | wgpu.TextureUsage.TEXTURE_BINDING
                ),
            )
            colour_tex = None
            # PRD-128 WP6: an anti-aliased frame resolves from an offscreen
            # colour target even at full scale.
            if separate:
                colour_tex = self.device.create_texture(
                    size=(full[0], full[1], 1),
                    format=self.format,
                    usage=(
                        wgpu.TextureUsage.RENDER_ATTACHMENT
                        | wgpu.TextureUsage.TEXTURE_BINDING
                    ),
                )
            self._scene_target = (
                (full, separate),
                depth_tex,
                depth_tex.create_view(),
                colour_tex,
                None if colour_tex is None else colour_tex.create_view(),
            )
        _key, depth_tex, depth_view, _colour_tex, colour_view = self._scene_target
        return width, height, colour_view, depth_tex, depth_view

    @staticmethod
    def _geometry_signature(geom, kind: str) -> tuple:
        """What must be unchanged for a cached vertex buffer to still be right.

        Parameters
        ----------
        geom : PackedGeometry
            The geometry about to be drawn.
        kind : str
            Which interleave it takes.

        Returns
        -------
        tuple

        Notes
        -----
        Array *addresses*, not contents. The scene builder produces new arrays
        whenever anything changes -- numpy operations do not write in place --
        so an address is a sound identity and hashing tens of megabytes per
        frame would cost more than the work it saves. In-place mutation of an
        array a geometry already holds would defeat it; nothing in the builder
        does that, and `clear_caches` is there for anything that starts to.
        """
        def address(array):
            return None if array is None else (array.ctypes.data, array.shape)

        return (
            id(geom), kind,
            address(geom.positions), address(geom.colors), address(geom.radii),
            address(geom.normals), address(geom.indices),
            geom.meta.get("size"), bool(geom.meta.get("world_radius", False)),
            # The cluster permutation is folded into the interleaved buffer; a
            # cache that kept a pre-ordering while ``cluster`` changed would
            # draw the old run slices against the new table -- the two must
            # stay in lockstep.
            None if geom.cluster is None else (id(geom.cluster[0]), address(geom.cluster[1])),
        )

    def _geometry_bounds(self, geom) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Cached world ``(lo, hi, grow)`` for a geometry.

        ``lo``/``hi`` are the axis-aligned bounds of ``positions``; ``grow`` is
        an inflation for point geometry, whose drawn impostor rebuilds a quad
        around each centre that extends a radius past it -- a sphere's centre
        can sit off the viewport while its quad still peeks in, so its bounds
        are grown by the largest radius rather than culled at the centre.

        Keyed the same way the vertex cache is -- on the position array's
        address, not the geometry's identity -- so an in-place restructure
        that hands the geometry a new array cannot leave a stale box. The entry
        goes with its geometry, that is when the scene and the vertex cache
        have dropped it: it is found again only by that geometry, and a later
        one that gets the same address computes its own box.
        """
        key = (geom.positions.ctypes.data, geom.positions.shape)
        hit = self._bounds_cache.get(key)
        if hit is not None and hit[0]() is geom:
            return hit[1]

        p = geom.positions
        lo = p.min(axis=0)
        hi = p.max(axis=0)
        grow = np.zeros(3, dtype=np.float32)
        if geom.kind == "points" and geom.radii is not None and geom.radii.size:
            grow = np.broadcast_to(
                float(np.max(np.abs(geom.radii))), (3,)
            ).astype(np.float32)
        bounds = (lo, hi, grow)
        cache = self._bounds_cache

        def drop(ref, key=key):
            # not an entry that a later geometry has made at the same address
            if cache.get(key, (None,))[0] is ref:
                del cache[key]

        cache[key] = (weakref.ref(geom, drop), bounds)
        return bounds

    def _cull_clip(self, geom, mvp: np.ndarray) -> bool:
        """Whether this draw is provably off-frustum, so it can be skipped.

        The test is deliberately conservative: an object is culled only when
        every corner of its inflated AABB lands strictly outside the viewport
        on the *same* side (all to the left, all to the right, all above, or
        all below) in normalised device coordinates -- and only when no corner
        is at or behind the camera plane. Either way the bounding box -- and
        so everything drawn inside it -- contributes zero pixels, so skipping
        the draw is invisible.

        It is *permissive on purpose*: a box that crosses a plane, sits
        partially on-screen, or is anywhere near the edge is kept. Culling
        costs nothing, but culling something the picture needs is a defect, so
        the pass errs towards keeping.

        ``mvp`` is the effective view-projection for this draw -- the world
        frame the geometry's own vertices are mapped to screen by.
        """
        if os.environ.get("CHIMOL_CULL", "1") == "0":
            return False
        lo, hi, grow = self._geometry_bounds(geom)
        cs = np.array(
            [
                [lo[0] - grow[0], lo[1] - grow[1], lo[2] - grow[2]],
                [hi[0] + grow[0], lo[1] - grow[1], lo[2] - grow[2]],
                [lo[0] - grow[0], hi[1] + grow[1], lo[2] - grow[2]],
                [hi[0] + grow[0], hi[1] + grow[1], lo[2] - grow[2]],
                [lo[0] - grow[0], lo[1] - grow[1], hi[2] + grow[2]],
                [hi[0] + grow[0], lo[1] - grow[1], hi[2] + grow[2]],
                [lo[0] - grow[0], hi[1] + grow[1], hi[2] + grow[2]],
                [hi[0] + grow[0], hi[1] + grow[1], hi[2] + grow[2]],
            ],
            dtype=np.float32,
        )
        w = np.ones((8, 1), dtype=np.float32)
        clip = np.concatenate([cs, w], axis=1) @ np.asarray(mvp, dtype=np.float32).T
        ws = clip[:, 3]
        # Behind or crossing the camera plane: the usual NDC test is invalid
        # there, so keep it. Safe for the typical case -- objects wholly in
        # front -- without trusting reflected coordinates.
        if (ws <= 1e-6).any():
            return False
        ndc = clip[:, :2] / ws[:, None]
        return bool(
            ndc[:, 0].min() > 1.0
            or ndc[:, 0].max() < -1.0
            or ndc[:, 1].min() > 1.0
            or ndc[:, 1].max() < -1.0
        )

    def _visible_runs(self, geom, mvp: np.ndarray) -> list[tuple[int, int]]:
        """The clustered geometry's runs not provably off-frustum, merged.

        Per-cluster culling: the geometry was permuted at pack time so each
        cluster is a contiguous ``[first, count)`` run of the cached vertex
        buffer. Instead of projecting every instance (measured dead end --
        8.6 ms for 200k centres), project each cluster's AABB (a few thousand
        box corners total, one vectorised matmul) and keep only clusters that
        can reach the viewport. Returns ``(first_instance, count)`` slices of
        the *cached* buffer, so a spin culls whole runs and never rebuilds the
        vertices.

        **Merged into the minimal number of draws.** The table is
        Morton-ordered, so visible clusters form *contiguous blocks*: merging
        each block into one ``(first, sum-of-counts)`` draw keeps the cull's
        benefit (an off-screen middle chunk is dropped) without the tax of one
        ``draw()`` call per cluster -- on the 234k-bead nuclear pore, 915 tiny
        draws were 2-3x *slower* than the single all-instances draw, and
        merging takes it back to a few big draws.
        """
        table = geom.cluster[1]
        # Visibility is the shared, conservative test in stream.visible_mask so
        # the streaming levels and the per-cluster cull can never disagree.
        from .stream import visible_mask

        visible = visible_mask(table, np.asarray(mvp, dtype=np.float32))
        n_run = table.shape[0]
        firsts = table[:, 5].astype(np.int64)
        counts = table[:, 6].astype(np.int64)
        # Merge contiguous visible runs into one draw per block.
        merged: list[tuple[int, int]] = []
        block_start = -1
        block_end = 0
        for i in range(n_run):
            if visible[i]:
                if block_start < 0:
                    block_start = int(firsts[i])
                    block_end = int(firsts[i]) + int(counts[i])
                else:
                    block_end = int(firsts[i]) + int(counts[i])
            elif block_start >= 0:
                merged.append((block_start, block_end - block_start))
                block_start = -1
        if block_start >= 0:
            merged.append((block_start, block_end - block_start))
        return merged

    def _stream_buffers(self, geom, mvp: np.ndarray, point_scale: float):
        """(detail_vbo, detail_count, coarse_vbo, coarse_count) for this frame.

        LOD streaming for a clustered impostor geometry. Recomputes *only when
        the fine-resident set changes* (camera-dependent but stable frame to
        frame) and uploads only the new fine chunk -- the coarse impostors and
        the compacted fine range are rebuilt only on that change.
        """
        from .stream import level, build_detail, build_coarse, cluster_colours, visible_mask

        table = geom.cluster[1]
        budget = int(os.environ.get("CHIMOL_STREAM_FINE", "0") or 0)
        min_px = float(os.environ.get("CHIMOL_STREAM_MINPX", "1.0") or 1.0)

        # The cheap per-frame half: project the table, decide the fine set.
        fine, _near = level(table, mvp, proj_scale=point_scale, min_px=min_px, max_fine=budget)
        visible = visible_mask(table, mvp)
        fine = fine & visible
        coarse_idx = np.flatnonzero(~fine & visible)

        key = (id(geom), tuple(int(i) for i in np.flatnonzero(fine)))
        if not hasattr(self, "_stream_cache"):
            self._stream_cache = {}
        hit = self._stream_cache.get(key)
        if hit is not None:
            detail_vbo, detail_n, coarse_vbo, coarse_n = hit
            return detail_vbo, detail_n, coarse_vbo, coarse_n

        # Expensive half, only on a fine-set change: interleave + build + upload.
        # Only impostor-kind geometry reaches this branch. ``full`` is the
        # logical (n, 9) rows; detail/coarse slice them by cluster.
        spec = PIPELINES.get("impostor")
        full = spec.interleave(geom) if spec is not None else self.interleave_impostors(geom)
        detail = build_detail(full, table, fine)
        colours = cluster_colours(full, table)
        coarse = build_coarse(table, fine, colours, coarse_idx)

        # The impostor pipeline reads the packed 24-byte layout now, so the
        # uploaded detail/coarse buffers are packed too.
        def _mk(data: np.ndarray):
            if data.shape[0] == 0:
                data = np.zeros((1, 9), dtype=np.float32)
            data = self.pack_impostor_rows(data)
            return self.device.create_buffer_with_data(
                data=np.ascontiguousarray(data), usage=self._wgpu.BufferUsage.VERTEX
            )

        detail_vbo = _mk(detail)
        coarse_vbo = _mk(coarse)
        self._stream_cache[key] = (detail_vbo, int(detail.shape[0]), coarse_vbo, int(coarse.shape[0]))
        return detail_vbo, int(detail.shape[0]), coarse_vbo, int(coarse.shape[0])

    # -- the `.chm.pto` container: draw the mapped bytes ------------------- #
    def _chunk_vbo(self, key, rows):
        """One chunk's rows as a vertex buffer, cached under a VRAM budget.

        The bytes handed in are a slice of the mapped container, so the upload
        is the *only* copy on the path from disk to GPU: no interleave, no
        dtype view, no repack. Cached by chunk so a camera that comes back to
        where it was pays nothing, and evicted least-recently-used once the
        budget (``CHIMOL_CHM_VRAM``, 512 MB) is crossed -- the GPU half of the
        same residency argument ``ChunkResidency`` makes for the mapping.

        ``rows`` may be a **callable**, and from the draw paths it always is:
        producing the bytes means decompressing the chunk, and on a cache hit
        nobody wants them. Passing them positionally decompressed every
        resident chunk every frame -- 24.5 ms of a 84.5 ms frame on the
        mushroom, for bytes that were already on the GPU.
        """
        wgpu = self._wgpu
        cache = self.__dict__.setdefault("_chunk_vbo_cache", OrderedDict())
        counters = self.__dict__.setdefault(
            "chunk_stats", {"hits": 0, "uploads": 0, "uploaded_bytes": 0, "evictions": 0}
        )
        hit = cache.get(key)
        if hit is not None:
            cache.move_to_end(key)
            counters["hits"] += 1
            return hit[0]
        data = rows() if callable(rows) else rows
        buffer = self.device.create_buffer_with_data(
            data=data, usage=wgpu.BufferUsage.VERTEX
        )
        cache[key] = (buffer, len(data))
        counters["uploads"] += 1
        counters["uploaded_bytes"] += len(data)
        budget = int(os.environ.get("CHIMOL_CHM_VRAM", "") or (512 << 20))
        total = sum(n for _b, n in cache.values())
        while total > budget and len(cache) > 1:
            _key, (_buffer, n) = cache.popitem(last=False)
            total -= n
            counters["evictions"] += 1
        return buffer

    #: Volume-brick VRAM budget. Mirrors ``CHIMOL_CHM_VRAM``: bricks evict
    #: least-recently-used past this, and the frame asks for fewer.
    CHIMOL_VOL_VRAM = int(os.environ.get("CHIMOL_VOL_VRAM", "") or (512 << 20))

    def set_volume(self, view) -> None:
        """Stream one `.tomo.pto` volume (or ``None``); see :meth:`set_volumes`."""
        self.set_volumes([view] if view is not None else [])

    def set_volumes(self, views) -> None:
        """Stream N `.tomo.pto` volumes side by side.

        Optional, like `set_container`: a renderer without a volume path
        simply draws the scene. Each visible volume gets its own slice
        draws and its own accumulate/composite pass, in list order (the
        later volumes veil the earlier ones, like transparent objects).
        """
        self.__dict__["_volume_views"] = list(views or [])

    def _vol_texture(self, key, shape, make_bytes):
        """One tile as a 3-D ``r16float`` brick, cached under a VRAM budget.

        The samples are normalised to the container's stored value range and
        stored as half floats -- half the bytes of ``r32float``, filterable in
        core WebGPU, and a tomogram's dynamic range fits its 11-bit mantissa.
        Rows are padded to 256 bytes on upload: wgpu-native accepts a short
        row, a browser's WebGPU does not, and this path must work on both.
        """
        wgpu = self._wgpu
        cache = self.__dict__.setdefault("_vol_brick_cache", OrderedDict())
        counters = self.__dict__.setdefault(
            "vol_stats", {"hits": 0, "uploads": 0, "evictions": 0})
        hit = cache.get(key)
        if hit is not None:
            cache.move_to_end(key)
            counters["hits"] += 1
            return hit[0]
        data = make_bytes()
        nx, ny, nz = (max(int(n), 1) for n in shape)
        stride = max((nx * 2 + 255) // 256 * 256, 256)
        texture = self.device.create_texture(
            size=(nx, ny, nz), dimension="3d", format="r16float",
            usage=(wgpu.TextureUsage.COPY_DST
                   | wgpu.TextureUsage.TEXTURE_BINDING),
        )
        self.device.queue.write_texture(
            {"texture": texture, "origin": (0, 0, 0), "mip_level": 0},
            data, {"bytes_per_row": stride, "rows_per_image": ny},
            (nx, ny, nz),
        )
        cache[key] = (texture, nx * ny * nz * 2)
        counters["uploads"] += 1
        total = sum(n for _t, n in cache.values())
        while total > self.CHIMOL_VOL_VRAM and len(cache) > 1:
            _key, (texture, n) = cache.popitem(last=False)
            total -= n
            counters["evictions"] += 1
            texture.destroy()
        return texture

    def _volume_lut(self, view, channel: int = 0):
        """The 256-entry transfer-function texture for one channel.

        The Density panel's stops (`view.lut_levels`, value + rgba per stop,
        in the container's own value units) are what the texture holds when
        the user has moved the markers; otherwise the default comes from the
        container's stored stats by the same rule a map object opens with:
        transparent through the bulk of the histogram, rising from the
        densest ten percent to full at the maximum.

        PRD-126 WP4: the LUT is **per channel** -- a channel has its own
        stats, its own colormap (`view.channel_colormaps`, Vaa3D's
        ChannelTable) and its own stops (`view.channel_levels`); the flat
        `lut_levels`/`colormap` fields are the active channel's, so a
        single-channel volume (the common case, and every v1 file) reads
        exactly as before.
        """
        wgpu = self._wgpu
        from .colormaps import colormap_lut  # noqa: PLC0415

        active = int(getattr(view, "channel", 0))
        low, high, counts = view.index.channel_stats(channel)
        per_channel = getattr(view, "channel_levels", None) or {}
        stops = per_channel.get(channel) or (
            getattr(view, "lut_levels", None) if channel == active else None)
        colormaps = getattr(view, "channel_colormaps", None) or {}
        colormap = colormaps.get(channel) or (
            getattr(view, "colormap", "gray") if channel == active
            else "gray")
        stamp = getattr(view, "lut_stamp", None)
        version = (str(view.index.path), stamp, int(channel),
                   str(colormap),
                   tuple(sorted(
                       (float(s["level"]), tuple(float(c) for c in s["color"]))
                       for s in stops)) if stops else None)
        # One LUT per (volume, channel, transfer function), N volumes alive
        # at once: a single-slot cache thrashed -- every frame
        # rebuilt both LUTs while two volumes were open.
        cache = self.__dict__.setdefault("_vol_luts", OrderedDict())
        cached = cache.get(version)
        if cached is not None:
            cache.move_to_end(version)
            return cached
        span = max(high - low, 1e-12)
        ramp = np.zeros((1, 256, 4), dtype=np.uint8)
        if stops:
            # The panel's markers, straight: each stop's value maps to its
            # place in the range, colour and alpha interpolated between
            # stops. Below the first stop is transparent -- ice stays ice.
            xs = np.array([min(max((float(s["level"]) - low) / span, 0.0), 1.0)
                           for s in stops])
            order = np.argsort(xs)
            xs = xs[order]
            _cm = colormap_lut(colormap)
            colours = np.array(
                [np.pad(np.asarray(s["color"], dtype=np.float64)[:4], (0, 4 - min(len(s["color"]), 4)),
                        constant_values=1.0) for s in np.asarray(stops, dtype=object)[order]])
            x = np.linspace(0.0, 1.0, 256)
            for component in range(4):
                # Alpha is 0 below the first stop, as said above (and as the
                # map planes always drew it); `np.interp` alone holds the
                # first stop's value out to the left, which painted every
                # empty voxel of a map whose first stop is opaque (PRD-128
                # WP12 found it putting maps on the raymarch).
                left = 0.0 if component == 3 else None
                ramp[0, :, component] = np.clip(
                    np.interp(x, xs, colours[:, component], left=left) * 255.0, 0, 255
                ).astype(np.uint8)
        else:
            cumulative = np.cumsum(counts).astype(np.float64)
            total = cumulative[-1] if cumulative.size else 1.0
            quantile = np.searchsorted(cumulative, total * np.array(
                [0.84, 0.97, 0.999, 0.9999])).clip(0, 255) / 255.0
            # Colormap: a preset of `chimol.render.colormaps`
            # via `chimol.render.colormaps.colormap_lut`.
            cmap = colormap_lut(colormap)
            ramp[0, :, :3] = (cmap[:, :3] * 255).astype(np.uint8)
            x = np.linspace(0.0, 1.0, 256)
            alpha = np.interp(x, quantile, [0.0, 0.35, 0.75, 1.0])
            ramp[0, :, 3] = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
        texture = self.device.create_texture(
            size=(256, 1), format="rgba8unorm",
            usage=(wgpu.TextureUsage.COPY_DST
                   | wgpu.TextureUsage.TEXTURE_BINDING),
        )
        self.device.queue.write_texture(
            {"texture": texture, "origin": (0, 0, 0), "mip_level": 0},
            ramp.tobytes(), {"bytes_per_row": 256 * 4, "rows_per_image": 1},
            (256, 1, 1),
        )
        sampler = self.device.create_sampler(
            mag_filter=wgpu.FilterMode.linear,
            min_filter=wgpu.FilterMode.linear)
        cached = (texture, sampler, texture.create_view())
        cache[version] = cached
        # PRD-128 WP12: the values this transfer function gives any opacity,
        # for the march's empty-space skipping.
        from .vol_skip import opaque_range  # noqa: PLC0415
        self.__dict__.setdefault("_vol_lut_range", {})[id(texture)] = opaque_range(ramp[0, :, 3])
        while len(cache) > 8:
            cache.popitem(last=False)
        return cached

    def _volume_pipelines(self):
        """The slice and raymarch pipelines, built once on first use.

        The slice pipeline draws into the frame; the two ray pipelines draw
        into the volume's offscreen accumulation target (rgba16float) --
        MIP with a MAX blend (N tiles along a ray reduce to the true
        whole-volume maximum), composite with src-alpha over tiles the CPU
        sorted back-to-front. `vol_composite.wgsl` turns the accumulation
        into picture pixels once per frame (PRD-126 WP1: the inline
        src-alpha ray draws composited LUT(max1) over LUT(max2) instead of
        taking the max, which held GPU-vs-reference NCC at 0.24).
        """
        cached = self.__dict__.get("_vol_pipelines")
        if cached is not None:
            return cached
        wgpu = self._wgpu
        if self.__dict__.get("_vol_layout") is None:
            self.__dict__["_vol_layout"] = self.device.create_bind_group_layout(
                entries=[
                    {"binding": 0, "visibility": wgpu.ShaderStage.FRAGMENT,
                     "texture": {"sample_type": "float",
                                 "view_dimension": "3d"}},
                    {"binding": 1, "visibility": wgpu.ShaderStage.FRAGMENT,
                     "sampler": {"type": "filtering"}},
                    {"binding": 2, "visibility": wgpu.ShaderStage.FRAGMENT,
                     "texture": {"sample_type": "float"}},
                    {"binding": 3, "visibility": wgpu.ShaderStage.FRAGMENT,
                     "sampler": {"type": "filtering"}},
                    # PRD-128 WP12: the brick's macrocells (min, max), read
                    # with textureLoad by the march's empty-space skipping.
                    {"binding": 4, "visibility": wgpu.ShaderStage.FRAGMENT,
                     "texture": {"sample_type": "unfilterable-float",
                                 "view_dimension": "3d"}},
                ])
        layout = self.device.create_pipeline_layout(
            bind_group_layouts=[self._bind_layout,
                                self.__dict__["_vol_layout"]])
        blend = {
            "color": {"src_factor": wgpu.BlendFactor.src_alpha,
                      "dst_factor": wgpu.BlendFactor.one_minus_src_alpha,
                      "operation": wgpu.BlendOperation.add},
            "alpha": {"src_factor": wgpu.BlendFactor.one,
                      "dst_factor": wgpu.BlendFactor.one_minus_src_alpha,
                      "operation": wgpu.BlendOperation.add},
        }
        max_blend = {
            "color": {"src_factor": wgpu.BlendFactor.one,
                      "dst_factor": wgpu.BlendFactor.one,
                      "operation": wgpu.BlendOperation.max},
            "alpha": {"src_factor": wgpu.BlendFactor.one,
                      "dst_factor": wgpu.BlendFactor.one,
                      "operation": wgpu.BlendOperation.max},
        }
        pipelines = {}
        for name, module_name, target_blend, target_format in (
                ("vol_slice", "vol_slice.wgsl", blend, self.format),
                ("vol_ray_composite", "vol_ray.wgsl", blend, "rgba16float"),
                ("vol_ray_mip", "vol_ray.wgsl", max_blend, "rgba16float")):
            module = self.device.create_shader_module(
                code=load_wgsl(module_name))
            pipelines[name] = self.device.create_render_pipeline(
                layout=layout,
                vertex={"module": module, "entry_point": "vs_main",
                        "buffers": []},
                depth_stencil={
                    "format": wgpu.TextureFormat.depth24plus,
                    "depth_write_enabled": False,
                    # The engine's reversed-Z convention: test, never write.
                    "depth_compare": (
                        wgpu.CompareFunction.greater_equal if CHIMOL_REVERSED_Z
                        else wgpu.CompareFunction.less_equal),
                },
                fragment={"module": module, "entry_point": "fs_main",
                          "targets": [{"format": target_format,
                                       "blend": target_blend}]},
                primitive={"topology": wgpu.PrimitiveTopology.triangle_list},
            )
        self.__dict__["_vol_pipelines"] = pipelines
        return pipelines

    def _vol_composite_pipeline(self):
        """The fullscreen draw that resolves the volume accumulation."""
        cached = self.__dict__.get("_vol_composite_pipe")
        if cached is not None:
            return cached
        wgpu = self._wgpu
        if self.__dict__.get("_vol_composite_layout") is None:
            self.__dict__["_vol_composite_layout"] = (
                self.device.create_bind_group_layout(entries=[
                    {"binding": 0, "visibility": wgpu.ShaderStage.FRAGMENT,
                     "texture": {"sample_type": "float"}},
                    {"binding": 1, "visibility": wgpu.ShaderStage.FRAGMENT,
                     "sampler": {"type": "filtering"}},
                    {"binding": 2, "visibility": wgpu.ShaderStage.FRAGMENT,
                     "texture": {"sample_type": "float"}},
                    {"binding": 3, "visibility": wgpu.ShaderStage.FRAGMENT,
                     "sampler": {"type": "filtering"}},
                ]))
        layout = self.device.create_pipeline_layout(
            bind_group_layouts=[self._bind_layout,
                                self.__dict__["_vol_composite_layout"]])
        module = self.device.create_shader_module(
            code=load_wgsl("vol_composite.wgsl"))
        blend = {
            "color": {"src_factor": wgpu.BlendFactor.src_alpha,
                      "dst_factor": wgpu.BlendFactor.one_minus_src_alpha,
                      "operation": wgpu.BlendOperation.add},
            "alpha": {"src_factor": wgpu.BlendFactor.one,
                      "dst_factor": wgpu.BlendFactor.one_minus_src_alpha,
                      "operation": wgpu.BlendOperation.add},
        }
        pipeline = self.device.create_render_pipeline(
            layout=layout,
            vertex={"module": module, "entry_point": "vs_main",
                    "buffers": []},
            fragment={"module": module, "entry_point": "fs_main",
                      "targets": [{"format": self.format, "blend": blend}]},
            primitive={"topology": wgpu.PrimitiveTopology.triangle_list},
        )
        self.__dict__["_vol_composite_pipe"] = pipeline
        return pipeline

    def _vol_accum_texture(self, size):
        """The volume's offscreen accumulation target (LRU by size)."""
        wgpu = self._wgpu
        cached = self.__dict__.get("_vol_accum_tex")
        if cached is not None and cached[1] == tuple(size):
            return cached[0]
        if cached is not None:
            del cached                      # release before re-allocating
        texture = self.device.create_texture(
            size=(int(size[0]), int(size[1]), 1), format="rgba16float",
            usage=(wgpu.TextureUsage.RENDER_ATTACHMENT
                   | wgpu.TextureUsage.TEXTURE_BINDING
                   # COPY_SRC: the fidelity tests read the accumulation
                   # back to compare against the numpy reference.
                   | wgpu.TextureUsage.COPY_SRC),
        )
        self.__dict__["_vol_accum_tex"] = (texture, tuple(size))
        return texture

    def _vol_bind(self, texture, lut, cells):
        """Group 1 for one brick draw: the brick, its sampler, the LUT, its macrocells."""
        wgpu = self._wgpu
        cache = self.__dict__.setdefault("_vol_group_cache", {})
        lut_texture, lut_sampler, lut_view = lut
        key = (id(texture), id(lut_texture), id(cells))
        hit = cache.get(key)
        if hit is not None:
            return hit
        group = self.device.create_bind_group(
            layout=self.__dict__["_vol_layout"],
            entries=[
                {"binding": 0,
                 "resource": texture.create_view(dimension="3d")},
                {"binding": 1, "resource": self.__dict__.setdefault(
                    "_vol_sampler", self.device.create_sampler(
                        mag_filter=wgpu.FilterMode.linear,
                        min_filter=wgpu.FilterMode.linear))},
                {"binding": 2, "resource": lut_view},
                {"binding": 3, "resource": lut_sampler},
                {"binding": 4, "resource": cells.create_view(dimension="3d")},
            ])
        cache[key] = group
        return group

    def _vol_cells(self, key, make_values):
        """A brick's macrocell grid as an ``rg32float`` 3-D texture."""
        from .vol_skip import macrocells  # noqa: PLC0415

        wgpu = self._wgpu
        cache = self.__dict__.setdefault("_vol_cell_cache", OrderedDict())
        hit = cache.get(key)
        if hit is not None:
            cache.move_to_end(key)
            return hit
        cells = macrocells(make_values())                    # (cx, cy, cz, 2), [x, y, z]
        # The whole brick's bound, for skipping a tile outright.
        self.__dict__.setdefault("_vol_cell_range", {})[key] = (
            float(cells[..., 0].min()), float(cells[..., 1].max()))
        cx, cy, cz = cells.shape[:3]
        data = np.ascontiguousarray(cells.transpose(2, 1, 0, 3)).astype(np.float32)
        stride = max((cx * 8 + 255) // 256 * 256, 256)
        rows = np.zeros((cz * cy, stride), dtype=np.uint8)
        rows[:, :cx * 8] = data.view(np.uint8).reshape(cz * cy, cx * 8)
        texture = self.device.create_texture(
            size=(cx, cy, cz), dimension="3d", format="rg32float",
            usage=(wgpu.TextureUsage.COPY_DST | wgpu.TextureUsage.TEXTURE_BINDING),
        )
        self.device.queue.write_texture(
            {"texture": texture, "origin": (0, 0, 0), "mip_level": 0},
            rows.tobytes(), {"bytes_per_row": stride, "rows_per_image": cy},
            (cx, cy, cz),
        )
        cache[key] = texture
        while len(cache) > 4096:
            _k, old = cache.popitem(last=False)
            old.destroy()
        return texture

    #: Raymarch step budget at rest; the frame coarsens it while moving by
    #: steering the container's own adaptive rule.
    VOL_RAY_STEPS = 192.0

    def _draw_volume(self, rp, view, *, scene_anchor, mvp, view_m, proj,
                     fog_end, fog_scale, background, two_sided, point_scale,
                     light, clip_plane=None, slot_index=0,
                     ray_draws=None) -> int:
        """Draw a `.tomo.pto` volume's slices; record its ray tiles.

        Slices draw inline, blended against the depth the opaque objects
        left -- the transparent-object convention. The ray tiles (MIP /
        composite) cannot: their result is only correct when N tiles along
        one ray are reduced together, so each tile's uniform block and
        brick are appended to ``ray_draws`` and the caller renders them
        through :meth:`_draw_volume_rays` after the frame pass ends.

        One uniform block per tile, patched like a chunk's -- the same
        spare fields, the same float64 anchor arithmetic.
        """
        from .vol import TILE  # noqa: PLC0415, F401 - the profile's tile size

        now = time.perf_counter()
        previous = self.__dict__.get("_vol_frame_at")
        self.__dict__["_vol_frame_at"] = now
        if previous is not None:
            note = getattr(view, "note_frame", None)
            if callable(note):
                note(now - previous)

        slice_positions = getattr(view, "slice_positions", None)
        if slice_positions is None:
            slice_positions = view.center
        mode = getattr(view, "render_mode", "slices")
        slice_axes = (0, 1, 2) if "slices" in mode else ()
        raymarch = "mip" in mode or "composite" in mode or mode == "volume"
        # MIP slab on slices is a real, default-off option on the VolView
        # (`VolView.slice_mip`), not implied by the render mode.
        mip = bool(getattr(view, "slice_mip", False))

        # The channel table: every visible channel draws, in
        # index order, each through its own LUT -- a merge composites the
        # channels the way Vaa3D's ChannelTable does; a single-channel
        # volume (and every v1 file) is the one-channel case.
        channels = list(range(len(view.index.channels)))
        visible = getattr(view, "channels_visible", None)
        if visible is not None:
            channels = [c for c in channels
                        if c < len(visible) and bool(visible[c])]
        if not channels:
            self.stats.count("vol_tiles", 0)
            return slot_index

        index = view.index
        table = index.table
        pipelines = self._volume_pipelines()
        slice_pipeline = pipelines["vol_slice"]
        anchor64 = np.asarray(scene_anchor, dtype=np.float64)

        template = np.frombuffer(
            self._uniforms(
                mvp, view_m, proj, np.eye(4), fog_end, fog_scale, background,
                two_sided, 1.0, point_scale, True, light,
                clip_plane=clip_plane,
            ),
            dtype=np.float32,
        ).copy()
        assert template.size == self.UNIFORM_FLOATS
        try:
            stamp = index.path.stat()
            key0 = f"{index.path}:{stamp.st_mtime_ns}:{stamp.st_size}"
        except OSError:
            key0 = str(index.path)

        # The ray tiles draw back-to-front: the composite accumulation
        # pass chains src-alpha blends in draw order, so the near tile has
        # to be last. (MIP's MAX blend is order-free; sorting is harmless.)
        rot3 = np.asarray(view_m, dtype=np.float64)[:3, :3]
        trans = np.asarray(view_m, dtype=np.float64)[:3, 3]
        eye_rel = -rot3.T @ trans
        dir_rel = -rot3[2, :]
        n = np.linalg.norm(dir_rel)
        if n > 1e-12:
            dir_rel = dir_rel / n

        current = None
        drawn = 0
        total_rows = 0
        for channel in channels:
            level, rows = view.select(mvp, view_m, point_scale,
                                      anchor=scene_anchor, channel=channel)
            if not len(rows):
                if not slice_axes:
                    continue
                rows = np.empty(0, dtype=np.int64)
            total_rows += len(rows)
            voxel = index.voxel_size(level)      # world, anisotropic
            lo_value, hi_value, _counts = index.channel_stats(channel)
            v_span = max(float(hi_value) - float(lo_value), 1e-12)
            lut = self._volume_lut(view, channel)

            channel_ray_rows = []
            if raymarch and ray_draws is not None:
                for position in rows:
                    lo, hi = index.tile_bounds(int(position))
                    centre_rel = (np.asarray(lo, float)
                                  + np.asarray(hi, float)) * 0.5 - anchor64
                    channel_ray_rows.append(
                        (float((centre_rel - eye_rel) @ dir_rel),
                         int(position)))
                channel_ray_rows.sort(key=lambda pair: -pair[0])
                # far first
            channel_ray_entries = []
            channel_ray_positions = []

            for position in rows:
                row = table[int(position)]
                tile_lo, tile_hi = index.tile_bounds(int(position))
                tile_lo = tile_lo - anchor64
                extent = np.asarray(row["shape"], dtype=np.float64) * voxel
                shape = tuple(int(n) for n in row["shape"])

                def _bytes(position=int(position), shape=shape,
                           lo_value=float(lo_value), v_span=float(v_span)):
                    tile = np.asarray(view.residency.tile(position),
                                      dtype=np.float32)
                    normalised = ((tile - lo_value) / v_span).astype("<f2")
                    packed = np.ascontiguousarray(
                        normalised.transpose(2, 1, 0)).view("u1")
                    packed = packed.reshape(shape[2] * shape[1], shape[0] * 2)
                    stride = max((shape[0] * 2 + 255) // 256 * 256, 256)
                    buffer = np.zeros((shape[2] * shape[1], stride), dtype="u1")
                    buffer[:, : shape[0] * 2] = packed
                    return buffer.tobytes()

                brick = self._vol_texture(
                    (key0, level, int(row["offset"])), shape, _bytes)

                def _values(position=int(position), lo_value=float(lo_value),
                            v_span=float(v_span)):
                    tile = np.asarray(view.residency.tile(position), dtype=np.float32)
                    return (tile - lo_value) / v_span

                cells = self._vol_cells((key0, level, int(row["offset"]), float(lo_value),
                                         float(v_span)), _values)

                base = self.UNIFORM_MESH_ANCHOR
                # The slice draws: one per axis, inline in the frame pass.
                for which in ([a for a in slice_axes]
                              if slice_axes else []):
                    block = template.copy()
                    block[base:base + 3] = tile_lo
                    block[self.UNIFORM_CHUNK_RANGE] = lo_value
                    block[self.UNIFORM_CHUNK_RANGE + 1] = v_span
                    block[self.UNIFORM_CHUNK_RANGE + 3] = (
                        float(which) + (3.0 if mip else 0.0)
                        + (8.0 if getattr(view, "crosshair", False) else 0.0))
                    rot = self.UNIFORM_CHUNK_ROT
                    block[rot:rot + 3] = extent
                    block[rot + 4:rot + 7] = voxel
                    # The reslice tilt rides the row's spare w lanes (WP12).
                    block[rot + 3] = float(
                        getattr(view, "reslice_pitch", 0.0))
                    block[rot + 7] = float(getattr(view, "reslice_yaw", 0.0))
                    block[rot + 8:rot + 11] = np.asarray(
                        slice_positions, dtype=np.float64) - anchor64
                    # gamma rides chunkRot[2].w on the slice path (the slice
                    # positions take xyz; the ray path applies gamma in the
                    # composite pass instead).
                    block[rot + 11] = float(getattr(view, "gamma", 1.0))
                    block[self.UNIFORM_CHUNK_RANGE + 2] = float(
                        getattr(view, "slice_alpha", 1.0))
                    if slice_pipeline is not current:
                        rp.set_pipeline(slice_pipeline)
                        current = slice_pipeline
                    _buffer, bind = self._uniform_slot(slot_index, block)
                    slot_index += 1
                    rp.set_bind_group(0, bind[0], [bind[1]])
                    rp.set_bind_group(1, self._vol_bind(brick, lut, cells))
                    rp.draw(6, 1, 0, 0)
                    drawn += 1
                # The ray tiles: recorded for the accumulation pass.
                if raymarch and ray_draws is not None:
                    # PRD-128 WP12: a tile with nothing the transfer function
                    # makes visible (composite), or nothing above zero (MIP,
                    # whose accumulation starts at zero), is not drawn at all.
                    from . import vol_skip  # noqa: PLC0415
                    ray_mip = "composite" not in mode
                    v_on, v_off = self.__dict__.get("_vol_lut_range", {}).get(
                        id(lut[0]), (-1e30, 1e30))
                    t_lo, t_hi = self.__dict__.get("_vol_cell_range", {}).get(
                        (key0, level, int(row["offset"]), float(lo_value), float(v_span)),
                        (-1e30, 1e30))
                    if vol_skip.ENABLED and (
                            (not ray_mip and (t_hi < v_on or t_lo > v_off))
                            or (ray_mip and t_hi <= 0.0)):
                        self.stats.count("vol_tiles_skipped", 1)
                        continue
                    block = template.copy()
                    block[base:base + 3] = tile_lo
                    block[self.UNIFORM_CHUNK_RANGE] = lo_value
                    block[self.UNIFORM_CHUNK_RANGE + 1] = v_span
                    ray_mip = "composite" not in mode
                    block[self.UNIFORM_CHUNK_RANGE + 2] = float(
                        self.VOL_RAY_STEPS)
                    block[self.UNIFORM_CHUNK_RANGE + 3] = float(ray_mip)
                    rot = self.UNIFORM_CHUNK_ROT
                    block[rot:rot + 3] = extent
                    block[rot + 4:rot + 7] = voxel
                    # PRD-128 WP12: empty-space skipping -- the opaque value
                    # range of this channel's transfer function, the cell size.
                    from . import vol_skip  # noqa: PLC0415
                    v_on, v_off = self.__dict__.get("_vol_lut_range", {}).get(
                        id(lut[0]), (-1e30, 1e30))
                    # Per-cell skipping in composite only: MIP can skip a cell
                    # only below the running maximum, which on noisy data it
                    # rarely is, and the checks then cost more than they save
                    # (measured: 0.64x).
                    block[rot + 8:rot + 12] = (v_on, v_off, float(vol_skip.CELL),
                                               1.0 if vol_skip.ENABLED and not ray_mip else 0.0)
                    # Gradient lighting (composite only) rides the voxel row's w.
                    block[rot + 7] = 1.0 if getattr(view, "lit", False) and not ray_mip else 0.0
                    channel_ray_entries.append(
                        (block, brick, bool(ray_mip), int(channel), cells))
                    channel_ray_positions.append(int(position))
                    drawn += 1
            # The sorted far-to-near order reaches the accumulation pass
            # (the entries were appended in `rows` order; one per tile).
            if channel_ray_entries and channel_ray_rows:
                by_pos = {position: entry for entry, position
                          in zip(channel_ray_entries, channel_ray_positions)}
                channel_ray_entries = [
                    by_pos[int(position)]
                    for _depth, position in channel_ray_rows
                    if int(position) in by_pos]
            ray_draws.extend(channel_ray_entries)
        self.stats.count("vol_tiles", int(total_rows))
        self.stats.count("vol_draws", drawn)
        return slot_index

    def _vol_composite_bind(self, accum_texture, lut):
        """Group 1 for the composite quad: accumulation, sampler, LUT."""
        wgpu = self._wgpu
        _lut_texture, lut_sampler, lut_view = lut
        cache = self.__dict__.setdefault("_vol_composite_groups", {})
        if len(cache) > 8:
            cache.clear()                 # a stale texture released on resize
        key = (id(accum_texture), id(lut_view))
        hit = cache.get(key)
        if hit is not None:
            return hit
        group = self.device.create_bind_group(
            layout=self.__dict__["_vol_composite_layout"],
            entries=[
                {"binding": 0, "resource": accum_texture.create_view()},
                {"binding": 1, "resource": self.__dict__.setdefault(
                    "_vol_sampler", self.device.create_sampler(
                        mag_filter=wgpu.FilterMode.linear,
                        min_filter=wgpu.FilterMode.linear))},
                {"binding": 2, "resource": lut_view},
                {"binding": 3, "resource": lut_sampler},
            ])
        cache[key] = group
        return group

    def _draw_volume_rays(self, encoder, view, ray_draws, *, colour_view,
                          depth_view, size, viewport, slot_index, mvp, view_m,
                          proj, light, background, fog_end, fog_scale,
                          two_sided, point_scale, clip_plane=None) -> int:
        """March the recorded ray tiles, then composite over the frame.

        Two passes:

        1. The **accumulation** pass draws every tile into an offscreen
           rgba16float target -- MIP tiles through a MAX blend so N tiles
           along one ray reduce to the true whole-volume maximum, composite
           tiles through src-alpha in the back-to-front order the CPU
           sorted. The frame's own depth is attached read-only: rays behind
           opaque geometry never contribute, which is the occlusion the
           inline draws always had.
        2. The **composite** pass draws one fullscreen quad over the
           frame's colour: the transfer function and gamma are applied
           here, exactly once per pixel, the way the reference viewer
           applies them at output.
        """
        wgpu = self._wgpu
        pipelines = self._volume_pipelines()
        accum = self._vol_accum_texture(size)

        # One accumulation + one composite quad per CHANNEL:
        # channels have their own stats, colormaps and LUTs, so their raw
        # values may not share a MAX blend -- each channel reduces to its
        # own picture, and the quads composite the channels over the frame
        # in channel order, the way Vaa3D's ChannelTable blends them.
        by_channel: dict = {}
        for entry in ray_draws:
            by_channel.setdefault(entry[3], []).append(entry)

        ray_mip = "composite" not in str(getattr(view, "render_mode", "mip"))
        for channel in sorted(by_channel):
            entries = by_channel[channel]
            lut = self._volume_lut(view, channel)
            rp = encoder.begin_render_pass(
                color_attachments=[{
                    "view": accum.create_view(),
                    "load_op": wgpu.LoadOp.clear,
                    "store_op": wgpu.StoreOp.store,
                    "clear_value": (0.0, 0.0, 0.0, 0.0),
                }],
                # The frame's depth, read-only: rays behind opaque geometry
                # never contribute. A read-only attachment takes neither a
                # clear value nor a store op.
                depth_stencil_attachment={
                    "view": depth_view,
                    "depth_read_only": True,
                },
            )
            rp.set_viewport(float(viewport[0]), float(viewport[1]),
                            float(viewport[2]), float(viewport[3]), 0.0, 1.0)
            current = None
            for block, brick, is_mip, _c, cells in entries:
                pipeline = pipelines[
                    "vol_ray_mip" if is_mip else "vol_ray_composite"]
                if pipeline is not current:
                    rp.set_pipeline(pipeline)
                    current = pipeline
                _buffer, bind = self._uniform_slot(slot_index, block)
                slot_index += 1
                rp.set_bind_group(0, bind[0], [bind[1]])
                rp.set_bind_group(1, self._vol_bind(brick, lut, cells))
                rp.draw(36, 1, 0, 0)
            rp.end()

            # The composite quad: this channel's LUT + gamma once, over the
            # frame's own colour (and over the channels drawn before it).
            quad = np.frombuffer(
                self._uniforms(
                    mvp, view_m, proj, np.eye(4), fog_end, fog_scale,
                    background, two_sided, 1.0, point_scale, True, light,
                    clip_plane=clip_plane,
                ),
                dtype=np.float32,
            ).copy()
            quad[self.UNIFORM_CLIP_INFO + 1] = float(size[0])
            quad[self.UNIFORM_CLIP_INFO + 2] = float(size[1])
            quad[self.UNIFORM_CHUNK_RANGE + 3] = float(ray_mip)
            quad[self.UNIFORM_CHUNK_ROT + 8] = float(
                getattr(view, "gamma", 1.0))
            rp2 = encoder.begin_render_pass(color_attachments=[{
                "view": colour_view,
                "load_op": wgpu.LoadOp.load, "store_op": wgpu.StoreOp.store,
            }])
            rp2.set_viewport(float(viewport[0]), float(viewport[1]),
                             float(viewport[2]), float(viewport[3]), 0.0, 1.0)
            rp2.set_pipeline(self._vol_composite_pipeline())
            _buffer, bind = self._uniform_slot(slot_index, quad)
            slot_index += 1
            rp2.set_bind_group(0, bind[0], [bind[1]])
            rp2.set_bind_group(1, self._vol_composite_bind(accum, lut))
            rp2.draw(3, 1, 0, 0)
            rp2.end()
        return slot_index

    def _subchunk_runs(self, container, chosen, bead_px, skip, *, mvp, view,
                       scene_anchor, occlusion) -> dict:
        """Which runs of each near chunk's rows are worth drawing.

        Shared by both container paths. The splat path went without it and
        drew every row of every chosen chunk -- 1.29M against the sphere
        path's 62k on the same mid-range frame, which is most of why one ran
        at 20 fps and the other at 64.

        Returns ``{position: ((first, count), ...)}`` for the chunks it
        sliced; a position that is absent draws whole, and one mapped to an
        empty tuple draws not at all.
        """
        from .stream import (  # noqa: PLC0415
            boxes_occluded, boxes_visible, frustum_planes,
        )

        # Slicing a near chunk. See `chm.ContainerView.subchunks`: a chunk is
        # 8192 atoms in a box that, from inside a structure, is wider than the
        # window, so neither the frustum test nor the occlusion test can say
        # anything about it -- it is on screen and it is in front. Its runs of
        # Morton-ordered rows can be tested individually, and an instanced draw
        # takes an offset, so a surviving run costs one more `draw` and nothing
        # else. Only chunks whose atoms are large on screen are worth the CPU:
        # a chunk of four-pixel spheres has no internal overdraw to remove.
        # Every slice of every chunk worth slicing, tested in **one** pass.
        # Doing it per chunk cost 80 ms of a 120 ms frame once the readback
        # stopped hiding it: a few hundred calls into numpy, each on sixteen
        # rows, is all overhead and no arithmetic.
        runs_for: dict = {}
        if self.CHUNK_SUBDIVIDE_PX > 0:
            planes = frustum_planes(mvp)
            # How far the picture moved since that depth was taken, in tiles.
            # The chunk test works this out for itself; the slices were using a
            # flat one-tile margin, which is fine frame to frame and badly
            # wrong the frame after a jump -- the camera is somewhere else and
            # the tiles describe a view that no longer exists, so slices get
            # tested against a stranger's depth buffer and vanish. One frame of
            # missing geometry on every teleport, and it recovers by itself the
            # next frame (the emptier picture writes an emptier depth buffer),
            # which is exactly the kind of fault that hides from a settled
            # benchmark.
            pyramid = occlusion[0] if occlusion is not None else None
            occluder_mvp = occlusion[1] if occlusion is not None else None
            slack = occlusion[2] - 1 if occlusion is not None else 0.0
            wanted = np.flatnonzero(
                (~skip) & (bead_px > self.CHUNK_SUBDIVIDE_PX)
            )
            boxes, ranges, owner, coarse, fanout = [], [], [], [], []
            for position in wanted:
                box, span, rough, group = container.subchunk_boxes(chosen[position])
                boxes.append(box)
                ranges.append(span)
                coarse.append(rough)
                owner.append(np.full(len(box), position, dtype=np.int64))
                # **How many fine boxes each coarse one covers, per chunk.**
                # It is 8 for a full chunk and 1 for a short one (a chunk under
                # 512 atoms is not worth splitting), and the batch used to keep
                # only the *last* chunk's value and repeat every coarse box by
                # it. Mixing the two -- which every object's tail chunk does --
                # then built a `keep` mask of the wrong length and indexed off
                # the end of `boxes`.
                fanout.append(np.full(len(rough), group, dtype=np.int64))
            if boxes:
                boxes = np.concatenate(boxes)
                ranges = np.concatenate(ranges)
                owner = np.concatenate(owner)
                offset = np.asarray(scene_anchor, dtype=np.float64)
                shift = np.concatenate([offset, offset])
                boxes = boxes - shift
                coarse = np.concatenate(coarse) - shift

                # **Two tiers, not one.** Ask about the octants first; a run
                # whose octant is off screen or buried never gets asked about
                # at all. On a dense mid-range view that is seven thousand box
                # tests down to a couple of thousand, and the test was the
                # largest CPU cost in the frame.
                rough_keep = boxes_visible(coarse, planes)
                if pyramid is not None:
                    alive = np.flatnonzero(rough_keep)
                    if alive.size:
                        rough_keep[alive] = ~boxes_occluded(
                            coarse[alive], occluder_mvp, pyramid,
                            margin=1 + int(np.ceil(slack)),
                        )
                keep = np.repeat(rough_keep, np.concatenate(fanout))
                if keep.any():
                    open_ = np.flatnonzero(keep)
                    keep[open_] = boxes_visible(boxes[open_], planes)
                if pyramid is not None:
                    # Only what survived the frustum. The occlusion test is the
                    # expensive one -- eight projected corners a box -- and
                    # asking it about boxes that are already off screen was two
                    # thirds of its work.
                    alive = np.flatnonzero(keep)
                    if alive.size:
                        keep[alive] = ~boxes_occluded(
                            boxes[alive], occluder_mvp, pyramid,
                            margin=1 + int(np.ceil(slack)),
                        )
                # Eye-space z of each run's nearest face; reversed-Z's ordering
                # is not needed here, only "which is closer to the camera".
                centres = (boxes[:, :3] + boxes[:, 3:]) * 0.5
                view_f = np.asarray(view, dtype=np.float64)
                run_depth = (centres @ view_f[:3, :3].T + view_f[:3, 3])[:, 2]
                if not keep.all():
                    runs_for = _merge_runs_batch(
                        ranges, keep, owner, run_depth, wanted
                    )

        return runs_for

    def _draw_container(self, rp, container, *, scene_anchor, mvp, view, proj,
                        normal_matrix, fog_end, fog_scale, background, two_sided,
                        point_scale, light, slot_index: int,
                        lod_scale: Optional[float] = None,
                        occluders=None, occluder_mvp=None,
                        clip_plane=None, section=None, plan=None) -> int:
        """Draw a `.chm.pto` container's visible cut, a draw per chunk.

        The per-chunk path: the fallback of the pooled one
        (:mod:`chimol.render.chunk_pool`, PRD-128 WP4) when the pool cannot
        hold the frame's chunks, and the whole path with ``CHIMOL_CHM_POOL=0``.
        ``plan`` is :meth:`_container_plan`'s, when the caller already made it.
        Returns the next slot index.
        """
        if plan is None:
            plan = self._container_plan(
                container, scene_anchor=scene_anchor, mvp=mvp, view=view,
                point_scale=point_scale, lod_scale=lod_scale, occluders=occluders,
                occluder_mvp=occluder_mvp, section=section)
        if plan is None:
            return slot_index
        plan = self._plan_drawn(plan)
        if any(k in chunk_pool.RASTER_KINDS for k in plan["kinds"]):
            plan = dict(plan, kinds=[chunk_pool.RASTER_KINDS.get(k, k) for k in plan["kinds"]])
        runs_for = self._subchunk_runs(
            container, plan["chosen"], plan["bead_px"], plan["splat"], mvp=mvp,
            view=view, scene_anchor=scene_anchor, occlusion=plan["occlusion"])
        blocks = self._container_blocks(
            plan, mvp=mvp, view=view, proj=proj, normal_matrix=normal_matrix,
            fog_end=fog_end, fog_scale=fog_scale, background=background,
            two_sided=two_sided, point_scale=point_scale, light=light,
            clip_plane=clip_plane, scene_anchor=scene_anchor)
        binds = self._uniform_slots(blocks)
        slot_index += len(plan["chosen"])
        return self._draw_container_chunks(
            rp, container, plan, binds, runs_for, slot_index)

    @staticmethod
    def _payload_key(container) -> str:
        """What a container's chunk payloads are cached under: its path **and what is at it**."""
        # Keyed by the container's path **and what is at it**, not by object
        # identity: an id() can be recycled by the allocator into a cache hit
        # for a different file.
        #
        # The path alone was wrong. It rested on "a reopened container is the
        # same bytes", which stopped being true the moment containers started
        # being rebuilt in place -- a format change rewrites the file under the
        # same name, and a session that had drawn the old one served vertex
        # buffers uploaded from its bytes against the new row layout. Twelve
        # bytes read at a stride of sixteen is garbage positions and garbage
        # colours; it comes out magenta.
        try:
            stamp = container.index.path.stat()
            return f"{container.index.path}:{stamp.st_mtime_ns}:{stamp.st_size}"
        except OSError:                     # a container that has been unlinked
            return str(container.index.path)

    def _container_plan(self, container, *, scene_anchor, mvp, view, point_scale,
                        lod_scale=None, occluders=None, occluder_mvp=None,
                        section=None) -> Optional[dict]:
        """Which chunks a `.chm.pto` frame draws, how, and in what order.

        Shared by the per-chunk draw (:meth:`_draw_container`) and the pooled
        one. ``None`` when nothing is drawn.

        The per-chunk draw used to be defended here as "a few hundred draws,
        each needing its own uniform anyway". Measured on the mushroom's near
        field it was ~470 draws and 13 ms of Python a frame, 5.6 ms of it the
        CPU slice cull; the pooled path moves the per-chunk values into a
        storage table and the slice cull into a compute pass.
        """
        # What the last frame cost, so the container can steer its own detail.
        # The interval between draws is the frame period -- which is the number
        # a viewer actually feels, GPU time included and no timestamp queries
        # needed.
        now = time.perf_counter()
        previous = self.__dict__.get("_chunk_frame_at")
        self._chunk_frame_at = now
        # PRD-129: the cut is the GPU's, over a plan of the cut and its
        # ancestors (`nanite/container.py`), unless the opt-in fade is on --
        # its weights are the CPU's.
        gpu_cut = (nanite_container.ENABLED
                   and float(getattr(container, "fade_band", 1.0)) <= 1.0
                   and callable(getattr(container, "plan_cut", None)))
        if gpu_cut and getattr(container, "adaptive", False):
            # One setting: `detail_px = tau * 12`, steered by the renderer's
            # one controller (the container's own hill climb, same rule).
            container.detail_px = self._container_detail_px(container, now)
        elif previous is not None:
            note = getattr(container, "note_frame", None)
            if callable(note):
                note(now - previous)

        # The level is chosen against the *surface's* pixels, not the render
        # target's. They differ while `render_scale` is down, and letting the
        # detail follow the scale would swap the geometry every time the
        # camera starts and stops moving -- the pop this whole path exists to
        # avoid. Shading gets cheaper during a drag; the model does not change.
        table = container.scene_table
        from .chm import ROW_GAUSS  # noqa: PLC0415
        from .stream import (  # noqa: PLC0415
            chunk_bead_pixels, min_pyramid,
        )

        # Built before the traversal so the traversal itself can use it.
        occlusion = None
        if occluders is not None and self.CHUNK_OCCLUDE:
            # Measured on **last frame's cut**, not on the root node. The root
            # is the whole model, and from inside a cell its centre is behind
            # the camera, where a projected position is meaningless -- so the
            # motion came back as `inf`, the frame declined to cull, and
            # occlusion was silently off at every distance the camera was
            # inside the structure. It looked like it worked because 1000 A
            # happens to leave the root in front.
            #
            # The previous frame's chunks are the right sample by construction:
            # they were on screen, and they are the same frame the depth buffer
            # came from.
            witness = self.__dict__.get("_chunk_last_ids")
            slack = (
                float("inf") if witness is None or not len(witness)
                else _tile_motion(table, witness, occluder_mvp, mvp,
                                  scene_anchor, occluders.shape)
            )
            if slack <= self.CHUNK_OCCLUDE_MAX_SLACK:
                occlusion = (min_pyramid(occluders), occluder_mvp,
                             1 + int(np.ceil(slack)))
            else:
                self.stats.count("occlusion_skipped", 1)

        proj_scale = point_scale if lod_scale is None else float(lod_scale)
        threshold = min(float(container.detail_px), float(container.max_bead_px))
        if gpu_cut:
            # The plan is reused while nothing it was made from has changed --
            # a still camera re-walks nothing.
            key = (id(container), id(table), np.asarray(mvp, np.float64).tobytes(),
                   np.asarray(view, np.float64).tobytes(), proj_scale, threshold,
                   np.asarray(scene_anchor, np.float64).tobytes(),
                   int(container.budget_bytes), occlusion is not None,
                   repr(section))
            cached = self.__dict__.get("_chunk_plan_cache")
            if cached is not None and cached[0] == key:
                self.stats.count("chunk_plan_reused", 1)
                self._chunk_last_ids = cached[1]["chosen"][cached[1]["drawn"]]
                return cached[1]
            planned = container.plan_cut(mvp, view, proj_scale, anchor=scene_anchor,
                                         occlusion=occlusion)
            chosen = planned.ids
            drawn = planned.drawn
        else:
            key = None
            chosen = container.select(mvp, view, proj_scale, anchor=scene_anchor,
                                      occlusion=occlusion)
            drawn = np.ones(len(chosen), dtype=bool)
            planned = None
        if not drawn.any():
            return None

        # Occlusion, against the depth the *previous* frame left behind. This
        # is the one that matters from inside a structure: the traversal has
        # already answered "is it on screen" and "is it big enough to open",
        # and neither question notices that a chunk is buried under a hundred
        # others. See `wgsl/hiz.wgsl` and `stream.chunk_occluded`.
        # The chunk-level occlusion pass that used to live here is gone: the
        # traversal above now answers the same question one level higher, where
        # a rejection also prunes the subtree.
        visible = np.ones(len(chosen), dtype=bool)

        weight = container.weight if (planned is None
                                       and len(container.weight) == len(chosen)) \
            else np.ones(len(chosen))

        # **A section is a cull, not just a discard.** The shader cuts each
        # sphere where the plane crosses it, which is what makes a cut face
        # look like a cut rather than a row of missing atoms; but a chunk
        # wholly on the far side has nothing to show at all. Dropping those
        # here means slicing *into* a structure costs less than not slicing
        # it, instead of the fragment shader paying a plane test for eleven
        # million atoms that were never going to appear.
        planes = _section_planes(section)
        if planes:
            extent = np.asarray(table["bounds"][chosen], dtype=np.float64)
            centre = (extent[:, :3] + extent[:, 3:]) * 0.5
            half = (extent[:, 3:] - extent[:, :3]) * 0.5
            for entry in planes:
                plane = np.asarray(entry, dtype=np.float64)
                norm = float(np.linalg.norm(plane[:3]))
                if norm <= 1e-12:
                    continue
                plane = plane / norm
                reach = half @ np.abs(plane[:3])      # farthest corner along n
                visible &= (centre @ plane[:3] + plane[3] + reach) >= 0.0
            self.stats.count("chunks_sectioned", int((~visible).sum()))
            if planned is not None:
                # An ancestor stays planned (its children link to it); only a
                # chunk no other chunk hangs off may leave the plan.
                visible |= ~planned.finest

        chosen, weight, drawn = chosen[visible], weight[visible], drawn[visible]
        plan_pos = np.flatnonzero(visible)
        if not drawn.any():
            return None
        splat = table["kind"][chosen] == ROW_GAUSS
        # `weight` is (N, 2): the share of pixels, and where the chunk's slice
        # of the dither range starts.
        share = weight[:, 0] if weight.ndim == 2 else weight
        base = weight[:, 1] if weight.ndim == 2 else np.zeros(len(weight))
        fading = share < 1.0 - 1e-3
        bead_px = chunk_bead_pixels(table, chosen, view, point_scale, scene_anchor)
        eye = (np.asarray(table["center"][chosen], dtype=np.float64)
               - np.asarray(scene_anchor, dtype=np.float64))
        view_f = np.asarray(view, dtype=np.float64)
        depth = (eye @ view_f[:3, :3].T + view_f[:3, 3])[:, 2]

        # Four ways to draw a chunk, and the order they go in is the whole of
        # the compositing story:
        #
        #   atoms, analytic  leaves that own their region and are big enough on
        #                    screen for an intersection to show.
        #   atoms, early-Z   leaves that own their region and are not. No
        #                    `frag_depth`, so the GPU rejects what it cannot
        #                    see -- a third of a dense frame.
        #   atoms, fading    leaves mid-handover: blended at their weight.
        #   Gaussians        every parent level, blended at its weight.
        #
        # The opaque two first, then the blended two **back to front**: a splat
        # and a fading sphere have no silhouette to depth-test against, so they
        # composite over what is already there rather than competing with it.
        # The nearest few atom chunks that are big enough on screen for an
        # intersection to show; everything else takes the early-Z path.
        # **In front of the camera, and not wrapped around it.** Ranking the
        # candidates by centre depth alone spent the whole analytic budget on
        # the chunks the camera was *inside*: at 60 A all eight slots went to
        # boxes containing the camera, and the top-ranked one had a centre
        # 9.9 A **behind** it -- `chunk_bead_pixels` divides by eye depth, so a
        # chunk straddling the camera plane came back at 6.3e9 pixels and won
        # every sort. Those chunks contribute least (most of their atoms are
        # behind the camera or culled), so the ones actually filling the screen
        # were left on the cheap path, and dropping the budget to four changed
        # not one pixel -- which is what put the bug on the screen.
        #
        # So: in front, camera outside the box, and then **largest on screen
        # first** rather than nearest, because an intersection between two
        # spheres is only visible when the spheres are big.
        extent = np.asarray(table["bounds"][chosen], dtype=np.float64)
        box_radius = np.linalg.norm(extent[:, 3:] - extent[:, :3], axis=1) * 0.5
        candidate = (
            drawn & (~splat) & (~fading)
            & (bead_px > self.CHUNK_ANALYTIC_PX)
            & (depth < 0.0)
            & ((-depth) > box_radius)
        )
        analytic = np.zeros(len(chosen), dtype=bool)
        if candidate.any():
            near = np.flatnonzero(candidate)
            near = near[np.argsort(-bead_px[near])][:self.CHUNK_ANALYTIC_NEAR]
            analytic[near] = True
        # PRD-130 L3: **a chunk whose rows are all a pixel or two is not
        # rasterised by the rasteriser.** Its largest row, at the chunk's
        # nearest point, is under `RASTER_PX` of radius: the compute
        # rasteriser (`chunk_pool.ChunkPool.raster`) draws it -- one thread a
        # row, an atomic per pixel -- and a full-screen resolve shades it.
        # Only on the pooled path (the per-chunk one maps it back).
        point = np.zeros(len(chosen), dtype=bool)
        if chunk_pool.RASTER and self.RASTER_PX > 0.0:
            # A Gaussian level is judged by its *typical* stand-in (`bead`,
            # twice the median spread), not its largest: a level's sigma_max
            # is set by a few Morton-jump outliers at ~3x the median, which
            # kept every level-1 chunk of the far view on the quad path at
            # 55 ns a row. The outliers are drawn clamped to `RASTER_MAX_PX`.
            reach_world = np.where(
                splat, chunk_pool.RASTER_GAUSS_REACH * 0.5
                * np.asarray(table["bead"][chosen], dtype=np.float64),
                np.asarray(table["r_max"][chosen], dtype=np.float64))
            nearest = (-depth) - box_radius
            with np.errstate(divide="ignore", invalid="ignore"):
                reach_px = reach_world * float(point_scale) / np.maximum(nearest, 1e-9)
            point = (drawn & (~fading) & (~analytic) & (nearest > 0.0)
                     & (reach_px <= self.RASTER_PX))
        fast = (~splat) & (~fading) & (~analytic) & (~point)
        solid_splat = splat & (~fading) & (~point)
        # **Two kinds of handover, because two kinds of geometry.** A Gaussian
        # splat has no silhouette to depth-test against and is genuinely
        # translucent, so its fade is an alpha weight and it draws back to
        # front. A sphere is opaque, and weighting *its* alpha meant blending a
        # hundred thousand of them into mush that changed with submission order
        # -- so it fades by stochastic coverage instead, stays opaque, and joins
        # the front-to-back opaque draws where the depth test can reject it.
        blend_fade = splat & fading
        dither_fade = (~splat) & fading
        blended = blend_fade

        far_first = np.flatnonzero(blended)[np.argsort(depth[blended])]

        # The opaque draws go **front to back**, which is what lets the depth
        # test reject a hidden fragment before it shades. Inside a structure
        # hundreds of layers deep that is most of the frame: unsorted, some
        # angles of a rotation measured 500 ms with no uploads at all -- pure
        # overdraw. (The analytic spheres write `frag_depth` and cannot be
        # rejected early, which is why they get a depth pre-pass instead.)
        def near_first(mask):
            picked = np.flatnonzero(mask)
            return picked[np.argsort(-depth[picked])] if picked.size else picked

        sequence = np.concatenate([
            near_first(point & ~splat), near_first(point & splat),
            near_first(fast), near_first(analytic), near_first(dither_fade),
            near_first(solid_splat), far_first]).astype(np.int64)
        kinds = []
        for position in sequence:
            if point[position]:
                kinds.append("chunk_gauss_point" if splat[position] else "chunk_point")
            elif splat[position]:
                kinds.append("chunk_gauss_fade" if fading[position] else "chunk_gauss")
            elif fading[position]:
                kinds.append("chunk_impostor_fade")
            elif analytic[position]:
                kinds.append("chunk_impostor")
            else:
                kinds.append("chunk_impostor_fast")
        modes = ["blend" if blended[position] else "opaque" for position in sequence]
        strength = [float(share[position]) for position in sequence]
        dither = [float(base[position]) for position in sequence]
        chosen = chosen[sequence]
        bead_px = bead_px[sequence]
        drawn = drawn[sequence]
        self._chunk_last_count = int(drawn.sum())
        self._chunk_last_ids = chosen[drawn]
        out = {
            "table": table, "chosen": chosen, "kinds": kinds, "modes": modes,
            "strength": strength, "dither": dither, "bead_px": bead_px,
            "splat": splat[sequence], "occlusion": occlusion,
            "key0": self._payload_key(container), "drawn": drawn,
        }
        if planned is not None:
            # The GPU cut's inputs, in this record order.
            out["lod"] = nanite_container.records(
                table, planned, plan_pos[sequence], scene_anchor)
            out["cut_params"] = nanite_container.gpu_params(view, proj_scale, threshold)
            # A sectioned-away finest chunk left the plan; nobody links to it.
            self.__dict__["_chunk_plan_cache"] = (key, out)
        return out

    @staticmethod
    def _plan_drawn(plan: dict) -> dict:
        """``plan`` narrowed to the chunks its cut draws (the per-chunk path)."""
        drawn = plan.get("drawn")
        if drawn is None or bool(np.all(drawn)):
            return plan
        keep = np.flatnonzero(drawn)
        out = dict(plan)
        for name in ("chosen", "bead_px", "splat"):
            out[name] = plan[name][keep]
        for name in ("kinds", "modes", "strength", "dither"):
            out[name] = [plan[name][i] for i in keep]
        out["drawn"] = np.ones(len(keep), dtype=bool)
        out.pop("lod", None)
        out.pop("cut_params", None)
        return out

    def _container_detail_px(self, container, now: float) -> float:
        """The container's ``detail_px`` from the one ``tau``."""
        controller = self._nanite_controller()
        controller.adaptive = True
        self.__dict__["_container_steers"] = True
        base = nanite_lod.base_tau()
        low, high = getattr(container, "detail_range", (1.5, 40.0))
        per = nanite_container.PX_PER_TAU * max(base, 1e-6)
        controller.note_frame(now, low=float(low) / per, high=float(high) / per)
        return float(np.clip(nanite_container.threshold_px(controller.raw_tau()),
                             float(low), float(high)))

    def _container_blocks(self, plan, *, mvp, view, proj, normal_matrix, fog_end,
                          fog_scale, background, two_sided, point_scale, light,
                          clip_plane, scene_anchor) -> np.ndarray:
        """Every planned chunk's uniform block, as one ``(n, floats)`` array."""
        table, chosen = plan["table"], plan["chosen"]
        strength, dither = plan["strength"], plan["dither"]
        # One uniform block, patched. Every chunk's block is identical bar six
        # floats -- its anchor, its position scale and its radius range -- and
        # rebuilding all hundred of them per chunk was ~9 ms of a 90 ms frame
        # at 350 chunks, for four matrices that do not change within a frame.
        template = np.frombuffer(
            self._uniforms(
                mvp, view, proj, normal_matrix, fog_end, fog_scale,
                background, two_sided, 1.0, point_scale, True, light,
                clip_plane=clip_plane,
            ),
            dtype=np.float32,
        )
        assert template.size == self.UNIFORM_FLOATS
        rows_ = table[chosen]
        anchors = (np.asarray(rows_["anchor"], dtype=np.float64)
                   - np.asarray(scene_anchor, dtype=np.float64)).astype(np.float32)
        scales = np.asarray(rows_["pos_scale"], dtype=np.float32)
        # The placement rotation, if this container instances (see INDEX_ROW).
        rotations = (np.asarray(rows_["rot"], dtype=np.float32)
                     if "rot" in (table.dtype.names or ()) else None)
        r_mins = np.asarray(rows_["r_min"], dtype=np.float32)
        r_spans = np.asarray(rows_["r_max"], dtype=np.float32) - r_mins
        # PRD-128 WP16: every chunk's block at once, as one (n, floats) array
        # staged into the uniform ring in one copy -- not a template copy,
        # six slice writes and a `write_buffer` per chunk inside the loop.
        n_chosen = len(chosen)
        blocks = np.repeat(template[None, :], n_chosen, axis=0)
        if n_chosen:
            ma, cr = self.UNIFORM_MESH_ANCHOR, self.UNIFORM_CHUNK_RANGE
            blocks[:, ma:ma + 3] = anchors
            blocks[:, ma + 3] = scales
            blocks[:, cr] = r_mins
            blocks[:, cr + 1] = r_spans
            blocks[:, cr + 2] = np.asarray(strength, dtype=np.float32)
            # `.w`: where this chunk's slice of the dither range begins. The
            # fragment keeps itself when a screen-space hash lands in
            # [base, base + strength); parent and children partition [0, 1).
            blocks[:, cr + 3] = np.asarray(dither, dtype=np.float32)
            if rotations is not None:
                rot = np.asarray(rotations, dtype=np.float32).reshape(n_chosen, 3, 3)
                base_ = self.UNIFORM_CHUNK_ROT
                for row_index in range(3):
                    blocks[:, base_ + row_index * 4:base_ + row_index * 4 + 3] = rot[:, row_index]
        return blocks

    def _draw_container_chunks(self, rp, container, plan, binds, runs_for,
                               slot_index: int) -> int:
        """The per-chunk draw loop of :meth:`_draw_container`."""
        table, chosen = plan["table"], plan["chosen"]
        kinds, modes = plan["kinds"], plan["modes"]
        key0 = plan["key0"]
        current_kind = current_mode = None
        sliced = kept_runs = 0
        for position, chunk_id in enumerate(chosen):
            count = int(table["count"][chunk_id])
            if count <= 0:
                continue
            #: Six vertices, two triangles, per sphere. A circumscribed
            #: *triangle* -- three vertices, one primitive, 30% more
            #: fragments -- was tried on the theory that the frame is
            #: primitive-bound, and changed nothing at any distance
            #: (34/44/50/65 ms against 34/43/48/62). So the per-atom cost is
            #: not per-vertex or per-triangle either; it is per *instance*.
            #: Recorded because the experiment looks obviously right and is not.
            verts = 6
            runs = runs_for.get(position)
            if runs is None:
                runs = ((0, count),)
            elif not runs:
                continue
            else:
                sliced += 1
                kept_runs += len(runs)
            if kinds[position] != current_kind or modes[position] != current_mode:
                current_kind, current_mode = kinds[position], modes[position]
                rp.set_pipeline(self._pipeline(current_kind, current_mode))
            bind = binds[position]
            rp.set_bind_group(0, bind[0], [bind[1]])
            # **Keyed by payload, not by chunk id.** Several index rows can
            # name the same bytes at different placements; keying the GPU
            # buffer by chunk would upload one copy per placement and throw
            # away the whole point of instancing.
            rp.set_vertex_buffer(0, self._chunk_vbo(
                (key0, int(table["offset"][chunk_id])),
                lambda cid=chunk_id: container.rows(cid)))
            if current_kind == "chunk_impostor" and self.CHUNK_PREPASS:
                # **Depth first, then shade once.** An analytic sphere writes
                # `frag_depth`, which turns off early rejection, so inside a
                # structure hundreds of layers deep every hidden sphere shades.
                # A depth-only pass costs the geometry twice and the shading
                # once, and up close that is the whole frame.
                rp.set_pipeline(self._pipeline("chunk_impostor", "prepass"))
                for first, span in runs:
                    rp.draw(verts, span, 0, first)
                rp.set_pipeline(self._pipeline("chunk_impostor", "blend"))
            for first, span in runs:
                rp.draw(verts, span, 0, first)
                self.stats.draw(current_kind, span, verts)
        if sliced:
            self.stats.count("chunks_sliced", sliced)
            self.stats.count("chunk_runs", kept_runs)
        return slot_index

    def _draw_oit(self, encoder, entries, colour_view, depth_view, viewport, *, mvp, view,
                  proj, normal_matrix, fog_end, fog_scale, background, two_sided,
                  point_scale, light, clip_plane, depth_scale) -> None:
        """Translucent objects through weighted blended OIT.

        Accumulate, composite over ``colour_view``, then write the front layer
        into the depth buffer for what reads depth afterwards (the outline).
        """
        wgpu = self._wgpu
        state = self.__dict__.get("_oit_state")
        if state is None:
            state = self.__dict__["_oit_state"] = oit.WeightedOIT(self)
        accum, reveal = state.targets()
        binds = []
        for obj, kind in entries:
            geom = obj.geometry
            mesh_encode = None
            if kind == "mesh":
                self._vertex_buffer(geom, kind)
                mesh_encode = self._mesh_encode.get(self._geometry_signature(geom, kind))
            opacity = 1.0 if obj.material is None else float(obj.material.opacity)
            _ubo, bind = self._uniform_slot(0, self._uniforms(
                mvp, view, proj, normal_matrix, fog_end, fog_scale, background,
                two_sided or bool(geom.meta.get("two_sided", False)), opacity, point_scale,
                bool(geom.meta.get("world_radius", False)), self._object_rig(light, obj),
                unlit=bool(geom.meta.get("unlit", False)), mesh_encode=mesh_encode,
                clip_plane=self._clip_for(obj, clip_plane), mask_bias=depth_scale))
            binds.append(bind)

        def draw(rp, geom, kind):
            rp.set_vertex_buffer(0, self._vertex_buffer(geom, kind))
            rule = PIPELINES.get(kind).draw
            if rule.mode == "instanced":
                rp.draw(rule.vertices_per_instance, rule.instance_count(geom), 0, 0)
            else:
                rp.set_index_buffer(self._index_buffer(geom), wgpu.IndexFormat.uint32)
                rp.draw_indexed(int(geom.indices.size), 1, 0, 0, 0)

        rp = encoder.begin_render_pass(
            color_attachments=[
                {"view": accum, "clear_value": (0, 0, 0, 0),
                 "load_op": wgpu.LoadOp.clear, "store_op": wgpu.StoreOp.store},
                {"view": reveal, "clear_value": (1, 1, 1, 1),
                 "load_op": wgpu.LoadOp.clear, "store_op": wgpu.StoreOp.store},
            ],
            depth_stencil_attachment={"view": depth_view, "depth_load_op": wgpu.LoadOp.load,
                                      "depth_store_op": wgpu.StoreOp.store})
        rp.set_viewport(*viewport, 0.0, 1.0)
        for (obj, kind), bind in zip(entries, binds):
            rp.set_pipeline(state.pipeline(kind))
            rp.set_bind_group(0, bind[0], [bind[1]])
            draw(rp, obj.geometry, kind)
            self.stats.draw(kind, 1, 0)
        rp.end()
        state.composite(encoder, colour_view, viewport)
        # The front layer's depth, for the outline and every later reader --
        # what `transparency_mode 1`'s pre-pass always left there.
        rp = encoder.begin_render_pass(
            color_attachments=[{"view": colour_view, "load_op": wgpu.LoadOp.load,
                                "store_op": wgpu.StoreOp.store}],
            depth_stencil_attachment={"view": depth_view, "depth_load_op": wgpu.LoadOp.load,
                                      "depth_store_op": wgpu.StoreOp.store})
        rp.set_viewport(*viewport, 0.0, 1.0)
        for (obj, kind), bind in zip(entries, binds):
            rp.set_pipeline(self._pipeline(kind, "prepass"))
            rp.set_bind_group(0, bind[0], [bind[1]])
            draw(rp, obj.geometry, kind)
        rp.end()
        self.stats.count("oit_objects", len(entries))

    def _draw_halo_mask(self, encoder, expanded, selected, depth_view, viewport, *,
                        mvp, view, proj, normal_matrix, fog_end, fog_scale, background,
                        two_sided, point_scale, light, clip_plane, slot_index) -> int:
        """The selection halo's mask: selected rows that are the visible surface.

        See :mod:`chimol.render.halo`. Returns the next slot index.
        """
        wgpu = self._wgpu
        state = self.__dict__.get("_halo_state")
        if state is None:
            state = self.__dict__["_halo_state"] = halo.SelectionHalo(self)
        entries = []
        for obj, kind, mode, copy_m in expanded:
            if (mode != "opaque" or copy_m is not None or kind not in halo.MASK_KINDS
                    or halo.is_marker(obj)):
                continue
            flags = state.flag_buffer(obj.geometry, kind, selected)
            if flags is not None:
                entries.append((obj, kind, flags))
        rp = encoder.begin_render_pass(
            color_attachments=[{"view": state.mask_view(), "clear_value": (0, 0, 0, 0),
                                "load_op": wgpu.LoadOp.clear, "store_op": wgpu.StoreOp.store}],
            depth_stencil_attachment={"view": depth_view,
                                      "depth_load_op": wgpu.LoadOp.load,
                                      "depth_store_op": wgpu.StoreOp.store})
        rp.set_viewport(*viewport, 0.0, 1.0)
        nudge = halo.DEPTH_NUDGE if CHIMOL_REVERSED_Z else -halo.DEPTH_NUDGE * 1e-2
        for obj, kind, flags in entries:
            geom = obj.geometry
            vbo = self._vertex_buffer(geom, kind)
            mesh_encode = (self._mesh_encode.get(self._geometry_signature(geom, kind))
                           if kind == "mesh" else None)
            _ubo, bind = self._uniform_slot(slot_index, self._uniforms(
                mvp, view, proj, normal_matrix, fog_end, fog_scale, background,
                two_sided or bool(geom.meta.get("two_sided", False)), 1.0, point_scale,
                bool(geom.meta.get("world_radius", False)), light,
                mesh_encode=mesh_encode, clip_plane=self._clip_for(obj, clip_plane),
                mask_bias=nudge))
            slot_index += 1
            rp.set_pipeline(state.pipeline(kind))
            rp.set_bind_group(0, bind[0], [bind[1]])
            rp.set_vertex_buffer(0, vbo)
            rp.set_vertex_buffer(1, flags)
            rule = PIPELINES.get(kind).draw
            if rule.mode == "instanced":
                rp.draw(rule.vertices_per_instance, rule.instance_count(geom), 0, 0)
            else:
                rp.set_index_buffer(self._index_buffer(geom), wgpu.IndexFormat.uint32)
                rp.draw_indexed(int(geom.indices.size), 1, 0, 0, 0)
            self.stats.count("halo_objects", 1)
        rp.end()
        state.live = bool(entries)
        return slot_index

    def _draw_wide_lines(self, rp, geom, vbo, rule, mode, vw, out_viewport, cut) -> None:
        """Draw a ``line_wide`` geometry in the forward pass.

        A segment narrower than a drawn pixel and a half -- the stated width at
        a reduced dynamic-resolution scale, or ``line_width 1`` -- is drawn as
        the line list: its rows are the line pipeline's own, and a quad that
        narrow covers what the line covers. Anything wider is one
        non-instanced triangle list whose vertices pull their segment from the
        line buffer (``vs_wide_pull``), with the view position passed on only
        when a section plane cuts the object (``cut``);
        ``CHIMOL_WIDE_LINES=instanced`` keeps WP11's instanced strip for
        comparison.
        """
        segments = rule.instance_count(geom)
        if segments <= 0:
            return
        width = self._wide_line_range(geom, vw, 1, out_viewport)[0]
        how = os.environ.get("CHIMOL_WIDE_LINES", "pull")
        if width < 1.5 and how != "instanced":
            rp.set_pipeline(self._pipeline("line", mode))
            rp.set_vertex_buffer(0, vbo)
            rp.draw(2 * segments, 1, 0, 0)
            self.stats.draw("line", 1, 2 * segments)
            return
        if how == "instanced":
            rp.set_pipeline(self._pipeline("line_wide", mode))
            rp.set_vertex_buffer(0, vbo)
            rp.draw(rule.vertices_per_instance, segments, 0, 0)
            self.stats.draw("line_wide", segments, rule.vertices_per_instance)
            return
        rp.set_pipeline(self._pipeline("line_wide_pull_clip" if cut else "line_wide_pull", mode))
        rp.set_bind_group(1, self._line_rows_group(vbo))
        rp.set_index_buffer(self._wide_line_indices(segments), self._wgpu.IndexFormat.uint32)
        rp.draw_indexed(6 * segments, 1, 0, 0, 0)
        self.stats.draw("line_wide", 1, 6 * segments)

    def _wide_line_indices(self, segments: int):
        """The shared index buffer of ``vs_wide_pull``: (0,1,2), (2,1,3) per
        segment over corners ``4 s + c``, grown by doubling and drawn as a
        prefix, so every wide-line geometry shares one buffer."""
        held = self.__dict__.get("_wide_line_ibo")
        if held is not None and held[0] >= segments:
            return held[1]
        n = max(int(segments), 1024, 2 * (held[0] if held else 0))
        base = (np.arange(n, dtype=np.uint32) * 4)[:, None]
        indices = (base + np.array([0, 1, 2, 2, 1, 3], dtype=np.uint32)).reshape(-1)
        buffer = self.device.create_buffer_with_data(
            data=indices, usage=self._wgpu.BufferUsage.INDEX)
        self.__dict__["_wide_line_ibo"] = (n, buffer)
        return buffer

    def _line_rows_group(self, vbo):
        """The bind group that exposes a line buffer to ``vs_wide_pull``."""
        cache = self.__dict__.setdefault("_line_rows_cache", OrderedDict())
        key = id(vbo)
        hit = cache.get(key)
        if hit is not None and hit[0] is vbo:
            cache.move_to_end(key)
            return hit[1]
        self._layout_for(("line_rows",))
        _layout, group_layouts = self.__dict__["_extra_layouts"][("line_rows",)]
        group = self.device.create_bind_group(
            layout=group_layouts[0],
            entries=[{"binding": 0, "resource": {"buffer": vbo, "offset": 0, "size": vbo.size}}],
        )
        cache[key] = (vbo, group)
        while len(cache) > 64:
            cache.popitem(last=False)
        return group

    @staticmethod
    def _wide_line_range(geom, vw, vh, out_viewport) -> tuple:
        """The `line_wide` uniform slot: width in drawn pixels, NDC per pixel.

        ``line_width`` is in output pixels; a frame drawn at a reduced
        dynamic-resolution scale draws it proportionally thinner so it comes
        out the same width after the upscale.
        """
        width = float(geom.meta.get("width", 1.0) or 1.0)
        out_w = float(out_viewport[2]) if out_viewport else float(vw)
        width *= float(vw) / max(out_w, 1.0)
        return (width, 0.0, 2.0 / max(float(vw), 1.0), 2.0 / max(float(vh), 1.0))

    def _clip_for(self, obj, clip_plane):
        """The view-space planes that cut ``obj``: every global one and its own."""
        own = self.__dict__.get("_object_clip") or {}
        if not own:
            return clip_plane
        oid = str(getattr(obj, "id", "") or "")
        mine = own.get(oid.split(":", 1)[0]) or own.get(oid) or []
        if not mine:
            return clip_plane
        return (list(clip_plane or []) + list(mine))[:6]

    @staticmethod
    def _object_rig(light, obj):
        """``light`` with ``obj``'s own ``material`` applied."""
        material = getattr(getattr(obj, "material", None), "lighting", None)
        if not material:
            return light
        from .lighting import material_rig_values  # noqa: PLC0415

        values = material_rig_values(material)
        return light.replace(**values) if values else light

    def _nanite_geometry(self, geom):
        """``(extended geometry, hierarchy)`` of an impostor object (PRD-129 N1).

        Built once per geometry (keyed like the vertex cache, holding the
        geometry so its arrays' addresses cannot be reused), pure NumPy.
        """
        cache = self.__dict__.setdefault("_nanite_cache", OrderedDict())
        key = self._geometry_signature(geom, "nanite")
        hit = cache.get(key)
        if hit is not None and hit[0] is geom:
            cache.move_to_end(key)
            return hit[1], hit[2]
        started = time.perf_counter()
        hierarchy = nanite_atoms.for_geometry(geom)
        extended = nanite_atoms.extended_geometry(geom, hierarchy)
        self.stats.count("nanite_build_ms", int((time.perf_counter() - started) * 1000.0))
        cache[key] = (geom, extended, hierarchy)
        while len(cache) > 4:
            cache.popitem(last=False)
        return extended, hierarchy

    def _mesh_dag(self, geom, cut=None):
        """``(DAG geometry, DAG)`` of a large mesh (PRD-129 N3), built lazily.

        The leaves first (cheap; every cut over them is the plain mesh); the
        simplified levels once ``cut``'s camera could draw them -- from the
        disk cache, else built in a background thread while the leaves draw
        (synchronously in the page). See ``nanite/meshes.py``.
        """
        cache = self.__dict__.setdefault("_mesh_dag_cache", OrderedDict())
        key = self._geometry_signature(geom, "mesh_dag")
        entry = cache.get(key)
        if entry is None or entry["geom"] is not geom:
            started = time.perf_counter()
            dag = nanite_meshes.leaves(geom)
            pos = np.asarray(geom.positions, dtype=np.float64)
            centre = (pos.min(axis=0) + pos.max(axis=0)) * 0.5
            entry = {"geom": geom, "leaves": (nanite_meshes.dag_geometry(geom, dag), dag),
                     "full": None, "future": None, "edge": nanite_meshes.median_edge(geom),
                     "sphere": np.array([*centre, np.linalg.norm(pos - centre, axis=1).max()])}
            self.stats.count("nanite_mesh_leaves_ms",
                             int((time.perf_counter() - started) * 1000.0))
            cache[key] = entry
            while len(cache) > 4:
                cache.popitem(last=False)
        cache.move_to_end(key)
        if entry["full"] is None:
            future = entry["future"]
            if future is not None:
                if future.done():
                    entry["full"] = future.result()
                    entry["future"] = None
            elif nanite_meshes.wants_levels(entry["edge"], entry["sphere"], cut):
                started = time.perf_counter()
                content = nanite_meshes.cache_key(geom)
                dag = nanite_meshes.load_cached(content)
                if dag is not None:
                    entry["full"] = (nanite_meshes.dag_geometry(geom, dag), dag)
                else:
                    def work(geom=geom, content=content):
                        built = nanite_meshes.build(geom)
                        nanite_meshes.store_cached(content, built)
                        return nanite_meshes.dag_geometry(geom, built), built
                    if nanite_meshes.threaded():
                        entry["future"] = nanite_meshes.submit(work)
                    else:
                        entry["full"] = work()
                self.stats.count("nanite_mesh_build_ms",
                                 int((time.perf_counter() - started) * 1000.0))
        return entry["full"] or entry["leaves"]

    def _mesh_culler(self):
        """The mesh cluster cut's GPU state (PRD-129 N3), built on first use."""
        culler = self.__dict__.get("_mesh_culler_state")
        if culler is None:
            culler = mesh_cull.MeshCuller(self.device, lambda name: (WGSL_DIR / name).read_text(encoding="utf-8"))
            self.__dict__["_mesh_culler_state"] = culler
        return culler

    def _nanite_controller(self):
        """The ``tau`` controller (PRD-129 N1; adaptive only where a host says so)."""
        controller = self.__dict__.get("_nanite_tau_controller")
        if controller is None:
            controller = nanite_lod.TauController()
            controller.adaptive = bool(getattr(self, "nanite_adaptive", False))
            self.__dict__["_nanite_tau_controller"] = controller
        controller.at_rest = bool(self.camera_at_rest)
        return controller

    def coarse_from_motion(self) -> bool:
        """Whether the last picture was coarser than one of a camera at rest would be."""
        controller = self.__dict__.get("_nanite_tau_controller")
        return controller is not None and controller.factor > 1.0 and not self.camera_at_rest

    def _nanite_tau(self) -> float:
        """This frame's pixel-error threshold ``tau``."""
        controller = self._nanite_controller()
        # A streamed container steers the same controller in every renderer
        # (as its own controller did); atom objects only where a host watches.
        controller.adaptive = (bool(getattr(self, "nanite_adaptive", False))
                               or bool(self.__dict__.get("_container_steers")))
        if not controller.adaptive:
            controller.factor = 1.0
        return controller.tau()

    def _static_batches(self):
        """The render-bundle runs of many small objects (PRD-129 G2)."""
        batches = self.__dict__.get("_static_batch_state")
        if batches is None:
            batches = static_batch.StaticBatches()
            self.__dict__["_static_batch_state"] = batches
        return batches

    def _static_runs(self, expanded, culled, vis_binds, clip_plane) -> dict:
        """``{first index: [(obj, kind, pipe_kind, mode), ...]}`` of batchable runs.

        A run is consecutive entries of ``expanded`` that
        :func:`static_batch.eligible` admits, at least
        :data:`static_batch.MIN_OBJECTS` long, so the draw order -- and with
        it the picture -- is the order the per-object loop would draw.
        """
        runs: dict = {}
        start, entries = None, []
        caps = bool(self.__dict__.get("_section_caps"))

        def close():
            if start is not None and len(entries) >= static_batch.MIN_OBJECTS:
                runs[start] = list(entries)

        for index, (obj, kind, mode, copy_m) in enumerate(expanded):
            own = self._clip_for(obj, clip_plane)
            pipe_kind = kind
            if kind == "mesh" and mode in ("opaque", "blend") and caps and own:
                pipe_kind = "mesh_capped"
            if static_batch.eligible(self, obj, kind, pipe_kind, mode, copy_m,
                                     culled=culled, vis_binds=vis_binds,
                                     clip_for_obj=own is not clip_plane):
                if start is None:
                    start, entries = index, []
                entries.append((obj, kind, pipe_kind, mode))
                continue
            close()
            start, entries = None, []
        close()
        return runs

    def _chunk_pool(self):
        """The pooled container state, built on first use."""
        pool = self.__dict__.get("_chunk_pool_state")
        if pool is None:
            pool = chunk_pool.ChunkPool(
                self.device, lambda name: (WGSL_DIR / name).read_text(encoding="utf-8"))
            self.__dict__["_chunk_pool_state"] = pool
        return pool

    def _draw_container_pooled(self, encoder, rp, frame, resume_pass, depth_tex, *,
                               mvp, view, proj, normal_matrix, fog_end, fog_scale,
                               background, two_sided, point_scale, light, clip_plane):
        """Draw a pooled container frame: one indirect draw per group and phase.

        The opaque groups' phase-1 survivors (and the solid ellipsoids, which
        are not culled) go into the pass that is open; the pass then ends, the
        container's own pyramid is built from the depth so far and phase 2
        re-tests what phase 1 deferred; a continuation pass draws those, then
        the blended groups, back to front as planned. Returns that pass.
        """
        pool = self._chunk_pool()
        groups = frame["groups"]
        template = np.frombuffer(self._uniforms(
            mvp, view, proj, normal_matrix, fog_end, fog_scale, background, two_sided,
            1.0, point_scale, True, light, clip_plane=clip_plane), dtype=np.float32)
        blocks = np.repeat(template[None, :], len(groups), axis=0)
        bases = np.array([g["base"] for g in groups], dtype=np.uint32)
        blocks[:, self.UNIFORM_MESH_ANCHOR] = bases.view(np.float32)
        binds = self._uniform_slots(blocks)

        def draw(rp, index, phase):
            group = groups[index]
            kind = chunk_pool.POOL_KIND[group["kind"]]
            store = "gauss" if group["kind"].startswith("chunk_gauss") else "atoms"
            bind = binds[index]
            modes = [group["mode"]]
            if group["kind"] == "chunk_impostor" and frame["prepass"]:
                modes = ["prepass", "blend"]
            for mode in modes:
                rp.set_pipeline(self._pipeline(kind, mode))
                rp.set_bind_group(0, bind[0], [bind[1]])
                rp.set_bind_group(1, pool.draw_group(self, store, phase))
                rp.draw_indirect(pool._cargs[phase], index * 16)
            self.stats.draw(group["kind"], 0, 6)

        raster = frame.get("raster")
        for index, group in enumerate(groups):
            if group["kind"] in chunk_pool.RASTER_KINDS:
                continue
            if group["culled"] or group["mode"] == "opaque":
                draw(rp, index, 0)
        if raster is not None:
            # PRD-130 L3: the compute-rasterised rows, one full-screen resolve
            # under the container's uniform block (any group's: only the
            # camera, the projection and the lights are read).
            rp.set_pipeline(self._pipeline("chunk_raster_resolve", "opaque"))
            rp.set_bind_group(0, binds[0][0], [binds[0][1]])
            rp.set_bind_group(1, pool.raster_group(self))
            rp.draw(3)
            self.stats.draw("chunk_raster_resolve", 0, 3)
        rp.end()
        pool.phase2(encoder, depth_tex, frame)
        rp = resume_pass()
        for index, group in enumerate(groups):
            if group["culled"]:
                draw(rp, index, 1)
        for index, group in enumerate(groups):
            if group["kind"] in chunk_pool.RASTER_KINDS:
                continue
            if not group["culled"] and group["mode"] != "opaque":
                draw(rp, index, 0)
        self.stats.count("chunk_pool_groups", len(groups))
        return rp

    #: Bytes between two blocks in the ring. WebGPU's
    #: ``minUniformBufferOffsetAlignment`` is 256 everywhere; the block is
    #: ``UNIFORM_FLOATS * 4`` = 560 bytes, so three alignment units.
    UNIFORM_STRIDE = 768
    #: Blocks per ring chunk: 768 KB. A frame that draws more opens another
    #: chunk rather than reallocating one already bound in this frame's passes.
    UNIFORM_RING_SLOTS = 1024

    def _uniform_slot(self, index: int, values: np.ndarray):
        """Stage one draw's uniform block; ``(buffer, (group, offset))``.

        Parameters
        ----------
        index : int
            Kept for the callers' bookkeeping; the ring hands out positions in
            the order blocks are staged, so two draws can never share one.
        values : bytes or numpy.ndarray
            The uniform block's contents (at most :attr:`UNIFORM_STRIDE` bytes).

        Returns
        -------
        tuple
            ``(buffer, (bind_group, dynamic_offset))``; bind with
            ``set_bind_group(0, group, [offset])``.

        Notes
        -----
        PRD-128 WP16. This used to be one uniform buffer *per draw position*
        and one ``write_buffer`` per draw -- a Python-to-native call per chunk
        of a streamed container, per object, per volume tile. Now every block
        of a frame is copied into a CPU staging array and the whole frame goes
        up in one ``write_buffer`` per ring chunk (:meth:`_flush_uniforms`,
        right before the submit), with each draw selecting its block by a
        dynamic offset. ``queue.write_buffer`` is ordered before the submit
        that follows it, so one buffer per chunk is enough: the previous
        frame's reads are complete by queue order before this frame's write
        lands.
        """
        del index  # positions are the ring's, in staging order
        raw = (np.frombuffer(values, dtype=np.uint8)
               if isinstance(values, (bytes, bytearray, memoryview))
               else np.ascontiguousarray(values).view(np.uint8).reshape(-1))
        if raw.size > self.UNIFORM_STRIDE:
            raise ValueError(f"uniform block of {raw.size} bytes exceeds the "
                             f"ring stride {self.UNIFORM_STRIDE}")
        position = self._ring_cursor
        self._ring_cursor += 1
        chunk_index, slot = divmod(position, self.UNIFORM_RING_SLOTS)
        while len(self._ring_chunks) <= chunk_index:
            self._ring_chunks.append(self._ring_chunk())
        chunk = self._ring_chunks[chunk_index]
        offset = slot * self.UNIFORM_STRIDE
        chunk["cpu"][offset:offset + raw.size] = raw
        chunk["used"] = max(chunk["used"], offset + self.UNIFORM_STRIDE)
        return chunk["buffer"], (chunk["group"], offset)

    def _uniform_slots(self, blocks: np.ndarray) -> list:
        """Stage ``(n, UNIFORM_FLOATS)`` blocks at once; ``[(group, offset)]``.

        The bulk form of :meth:`_uniform_slot` for a draw loop that knows all
        its blocks up front (the streamed container): the rows are scattered
        into the ring's staging arrays with one strided copy per ring chunk.
        """
        blocks = np.ascontiguousarray(blocks, dtype=np.float32)
        n = int(blocks.shape[0])
        out = []
        if n == 0:
            return out
        width = blocks.shape[1] * 4
        if width > self.UNIFORM_STRIDE:
            raise ValueError("uniform block exceeds the ring stride")
        raw = blocks.view(np.uint8).reshape(n, width)
        done = 0
        while done < n:
            position = self._ring_cursor
            chunk_index, slot = divmod(position, self.UNIFORM_RING_SLOTS)
            while len(self._ring_chunks) <= chunk_index:
                self._ring_chunks.append(self._ring_chunk())
            chunk = self._ring_chunks[chunk_index]
            take = min(n - done, self.UNIFORM_RING_SLOTS - slot)
            view = chunk["cpu"].reshape(self.UNIFORM_RING_SLOTS, self.UNIFORM_STRIDE)
            view[slot:slot + take, :width] = raw[done:done + take]
            chunk["used"] = max(chunk["used"], (slot + take) * self.UNIFORM_STRIDE)
            group = chunk["group"]
            out.extend((group, (slot + k) * self.UNIFORM_STRIDE) for k in range(take))
            self._ring_cursor += take
            done += take
        return out

    def _ring_chunk(self) -> dict:
        """One ring chunk: a buffer, its bind group and a staging array."""
        wgpu = self._wgpu
        size = self.UNIFORM_STRIDE * self.UNIFORM_RING_SLOTS
        buffer = self.device.create_buffer(
            size=size, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
        group = self.device.create_bind_group(
            layout=self._bind_layout,
            entries=[{
                "binding": 0,
                "resource": {"buffer": buffer, "offset": 0,
                             "size": self.UNIFORM_FLOATS * 4},
            }],
        )
        return {"buffer": buffer, "group": group,
                "cpu": np.zeros(size, dtype=np.uint8), "used": 0}

    def _flush_uniforms(self) -> None:
        """Upload this frame's staged blocks, one write per chunk, and rewind."""
        for chunk in self._ring_chunks:
            if chunk["used"]:
                self.device.queue.write_buffer(
                    chunk["buffer"], 0, chunk["cpu"][:chunk["used"]])
                chunk["used"] = 0
        self._ring_cursor = 0

    def _dummy_buffer(self):
        buf = getattr(self, "_dummy_vbo", None)
        if buf is None:
            self._dummy_vbo = buf = self.device.create_buffer_with_data(
                data=np.zeros(16, dtype=np.uint8), usage=self._wgpu.BufferUsage.VERTEX
            )
        return buf

    def _vertex_buffer(self, geom, kind: str):
        """The interleaved vertex buffer for a geometry, built once.

        Parameters
        ----------
        geom : PackedGeometry
            Geometry to draw.
        kind : str
            ``"impostor"``, ``"marker"``, ``"line"`` or ``"mesh"``.

        Returns
        -------
        wgpu.GPUBuffer
        """
        wgpu = self._wgpu
        key = self._geometry_signature(geom, kind)
        hit = self._vertex_cache.get(key)
        if hit is not None:
            self._vertex_cache.move_to_end(key)
            return hit[1]

        spec = PIPELINES.get(kind)
        data = spec.interleave(geom) if spec is not None else self.interleave(geom)
        # The colour slots are packed to unorm8x4 at the upload boundary (GPU
        # normalises them to 0..1 in the shader; no WGSL change). Streaming's
        # detail/coarse buffers pack through pack_impostor_rows for impostors.
        # `CHIMOL_PACK=0` keeps the logical float layout for an A/B size/timing
        # comparison (the pipeline then reads a wrong stride, so it is only for
        # measuring cache bytes / measurement, not for rendering).
        if os.environ.get("CHIMOL_PACK", "1") != "0":
            if kind in ("mesh", "mesh_instanced"):
                lo = data[:, 0:3].min(axis=0)
                span = float((data[:, 0:3].max(axis=0) - lo).max())
                scale = max(span / 32767.0, 1e-6)
                self._mesh_encode[key] = (lo, scale)
            data = self.pack_rows(np.ascontiguousarray(data), kind,
                                  self._mesh_encode.get(key))
        else:
            self._mesh_encode.pop(key, None)
        usage = wgpu.BufferUsage.VERTEX
        if kind in ("impostor", "cylinder", "mesh", "line_wide"):
            # Also the GPU cull's copy source, what the
            # visibility-buffer resolve reads its rows from (WP2), and what
            # the pulled wide lines read their segments from.
            usage |= wgpu.BufferUsage.STORAGE
        buffer = self.device.create_buffer_with_data(data=data, usage=usage)
        self._vertex_cache[key] = (geom, buffer, data.nbytes)
        held = sum(entry[2] for entry in self._vertex_cache.values())
        while len(self._vertex_cache) > 1 and held > _VERTEX_CACHE_BYTES:
            _, evicted = self._vertex_cache.popitem(last=False)
            held -= evicted[2]
        return buffer

    def _gpu_culler(self):
        """The GPU culling state, built on first use."""
        culler = self.__dict__.get("_gpu_culler_state")
        if culler is None:
            culler = gpu_cull.GpuCuller(
                self.device, lambda name: (WGSL_DIR / name).read_text(encoding="utf-8"))
            culler.reversed_z = CHIMOL_REVERSED_Z
            self.__dict__["_gpu_culler_state"] = culler
        return culler

    def _index_buffer(self, geom):
        """The index buffer for a geometry, uploaded once.

        It used to be created from ``geom.indices`` on every draw of every
        frame. For the 186k-atom virion's cartoon that is one 2.5M-triangle
        upload per frame: 80 of its 180 ms (``write_mapped`` alone was 31 ms)
        went into re-sending indices that had not changed since the cartoon
        was built. Keyed like the vertex cache -- on the array's address --
        and evicted with the same byte budget.
        """
        cache = self.__dict__.setdefault("_index_cache", OrderedDict())
        indices = geom.indices
        key = (id(geom), indices.ctypes.data, indices.shape)
        hit = cache.get(key)
        if hit is not None and hit[0] is geom:
            cache.move_to_end(key)
            return hit[1]
        buffer = self.device.create_buffer_with_data(
            data=indices, usage=self._wgpu.BufferUsage.INDEX
        )
        cache[key] = (geom, buffer, int(indices.nbytes))
        held = sum(entry[2] for entry in cache.values())
        while len(cache) > 1 and held > _VERTEX_CACHE_BYTES:
            _, evicted = cache.popitem(last=False)
            held -= evicted[2]
        return buffer

    def clear_caches(self) -> None:
        """Drop every cached buffer and texture.

        For a viewport that has become empty, a caller that mutates geometry
        arrays in place, and tests that want the next frame to be built from
        scratch.
        """
        self._vertex_cache.clear()
        self.__dict__.pop("_index_cache", None)
        self._bounds_cache.clear()
        self._mesh_encode.clear()
        self.__dict__.pop("_static_batch_state", None)
        self.__dict__.pop("_nanite_cache", None)
        self.__dict__.pop("_mesh_dag_cache", None)
        if "_mesh_culler_state" in self.__dict__:
            self.__dict__["_mesh_culler_state"].forget()
        if "_gpu_culler_state" in self.__dict__:
            self.__dict__["_gpu_culler_state"].clear()
        if hasattr(self, "_stream_cache"):
            self._stream_cache.clear()
        self._overlay_cache = None
        self._uniform_pool.clear()
        self._ring_chunks.clear()
        self._ring_cursor = 0

    def upload_overlay(self, image: np.ndarray):
        """Upload a premultiplied RGBA chrome image and return its texture.

        Parameters
        ----------
        image : numpy.ndarray
            ``(h, w, 4)`` uint8, **premultiplied**, the size of the target.

        Returns
        -------
        wgpu.GPUTexture
        """
        wgpu = self._wgpu
        data = np.ascontiguousarray(image, dtype=np.uint8)
        height, width = data.shape[:2]
        # The chrome is 12.9 MB at a retina viewport and is usually the *same*
        # 12.9 MB as last frame -- the panel cannot change while the camera is
        # being dragged. Re-uploading it was 4.2 ms of a 21 ms frame.
        signature = (width, height, data.tobytes() if data.nbytes <= _OVERLAY_HASH_LIMIT
                     else _fast_signature(data))
        if self._overlay_cache is not None and self._overlay_cache[0] == signature:
            return self._overlay_cache[1]
        texture = self.device.create_texture(
            size=(width, height, 1),
            format=wgpu.TextureFormat.rgba8unorm,
            usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST,
        )
        self.device.queue.write_texture(
            {"texture": texture, "origin": (0, 0, 0)},
            data,
            {"bytes_per_row": width * 4, "rows_per_image": height},
            (width, height, 1),
        )
        self._overlay_cache = (signature, texture)
        return texture

    def resize(self, width: int, height: int) -> None:
        """Change the framebuffer size the projection and point scale assume.

        The pipelines do not depend on it, so nothing is rebuilt; only the
        aspect ratio and the pixels-per-world-unit conversion change.
        """
        self.width, self.height = max(int(width), 1), max(int(height), 1)

    #: How many of the **nearest** chunks are drawn with the analytic sphere,
    #: which writes a per-pixel depth so spheres interpenetrate properly.
    #:
    #: Every chunk behind them takes the early-Z path, whose depth is the
    #: quad's. That is not a small saving: writing `frag_depth` turns off early
    #: fragment rejection, so inside a dense structure every hidden sphere
    #: still shades. Measured on the demo, zoomed into the densest region --
    #: 300 A: **14 -> 47 fps**; 60 A: 28 -> 99; 15 A: 31 -> 137; 5 A: 22 -> 146.
    #: It is the same observation cellVIEW makes (Le Muzic et al., 2015), which
    #: solves it with conservative depth output; WGSL has no such qualifier, so
    #: the near foreground gets the exact primitive and the rest gets the fast
    #: one. The reader is looking at the foreground.
    #: How many chunks get the analytic sphere -- per-pixel depth, so spheres
    #: interpenetrate instead of meeting as cards. It is the expensive path
    #: (`frag_depth` disables early rejection), so it is rationed.
    #:
    #: **Four, down from eight**, once the selection was fixed to rank chunks
    #: that are in front of the camera by how large their spheres are on
    #: screen. Halving it then costs 0% of pixels at 60 A, 0.3% at 300 and 2.2%
    #: at 150, and saves a quarter of the frame close up. Before the fix the
    #: budget was going to chunks the camera sat inside, where dropping it to
    #: four changed literally nothing -- which is how the bug was found.
    CHUNK_ANALYTIC_NEAR = 4

    #: Draw the container as **Gaussian splats** rather than impostor spheres.
    #:
    #: The reason is the level handover, not the look. Spheres are opaque, so a
    #: chunk and the children replacing it compete for the pixel, and every way
    #: of sharing it has failed: weighting alpha washes the model out and
    #: depends on submission order, so it smears under rotation; a stochastic
    #: dither keeps them opaque and order-free but leaves holes, because a 31 A
    #: Gaussian and the 7 A atoms it stands for do not cover the same pixels.
    #:
    #: Splats compose. They are summed into an offscreen field with `one, one`
    #: blending, so a parent at weight w and its children at 1-w add to one
    #: region's worth of density, in any order, with no dither and no holes.
    #:
    #: That fixes the *coverage* half of a handover and not the geometric half:
    #: measured in splat mode, fading still darkens the picture (luma 75 -> 70
    #: -> 67 at fade 1, 2, 3) because a coarse Gaussian's front surface is not
    #: at the depth of the atoms it stands for, so the accumulated depth -- what
    #: the resolve differentiates for its normals -- lands between two surfaces
    #: that both exist and neither of which is there. `fade_band` stays 1.0.
    #:
    #: Off by default: it is a different picture, not merely a faster one, and
    #: the container's coarse levels are anisotropic in the file while this
    #: path draws them isotropic (see `_splat_container`).
    CONTAINER_SPLAT = os.environ.get("CHIMOL_CHM_SPLAT", "0") != "0"

    #: The front-depth prepass in front of the accumulation (see
    #: `chunk_splat.wgsl`). On, because without it the field integrates through
    #: the model and the surface it reconstructs is inside out. Here as a knob
    #: only so the two can be compared on one scene rather than argued about.
    SPLAT_PREPASS = os.environ.get("CHIMOL_CHM_SPLAT_PREPASS", "1") != "0"

    #: What the container's field is resolved with: decay, iso level, opacity.
    #:
    #: Its own, because a container's density is not a scene object's. The
    #: default 0.5 was set for objects whose Gaussians are summed through the
    #: whole model; behind the prepass only the front slab contributes, so the
    #: same surface arrives at roughly half the density and the iso cut ate its
    #: silhouettes -- black rings around every protein on the membrane, 61% of
    #: the frame covered where the sphere path covers 100%. At 0.3 the four
    #: test angles cover 100.0/100.0/100.0/99.6%.
    #:
    #: Lowered again to 0.15 once the prepass wrote a *dome* rather than a
    #: flat stamp: what is left below the iso level is the fringe of a
    #: silhouette, and cutting it there is what drew the grey-black rim around
    #: every blob. At 0.15 the rim is gone and the surface has not visibly
    #: grown.
    #: Sharper and lower than it started, measured against the sphere path,
    #: which is what the eye compares this to. A decay of 2 spreads each
    #: splat so far that the picture came back at 65% of the sphere path's
    #: contrast and 74% of its fine detail -- smooth, pale, a blur. At 3.5
    #: the atoms are distinct again (contrast 33 against the sphere's 34,
    #: detail 76% against 72%), and the iso level has to come down with it:
    #: a faster falloff leaves every silhouette below the cut, which at 0.15
    #: drew a thick black outline around every object and at 0.03 draws none.
    SPLAT_GAUSS = (3.5, 0.03, 1.0)

    #: How many bands cel shading quantises the lighting into; 0 is off.
    #: On the class rather than the instance, like the other draw switches: a
    #: resize builds a fresh renderer and an instance flag would be lost.
    CEL_BANDS = float(os.environ.get("CHIMOL_CEL", "") or 0.0)

    #: How large the accumulation field is against the frame, per axis.
    #:
    #: The splat path is fill-bound: every splat blends into two float targets
    #: and a mid-range frame puts a million of them across the screen, which is
    #: 40 ms where the sphere path spends 15. Half a side is a quarter of the
    #: fragments. It costs resolution in the *field*, not in the picture -- the
    #: resolve samples it bilinearly and shades at full rate -- and at the
    #: distances that hurt, a splat is a pixel wide anyway.
    #: **One by default.** Half a side is a quarter of the fragments and it
    #: reads as one: a sixth of the picture's fine detail goes with it (63.5%
    #: of the energy above a quarter of Nyquist against 52.5%), and a
    #: smoothed surface was the complaint. Speed comes from the level
    #: ladder, not from resolving the field coarsely.
    SPLAT_FIELD = float(os.environ.get("CHIMOL_CHM_SPLAT_FIELD", "") or 1.0)

    #: Atoms smaller than this never need the analytic path at all: at a
    #: handful of pixels an intersection is a fraction of one.
    #: PRD-130 L3: a container chunk whose largest row is at most this many
    #: pixels of radius (at the chunk's nearest point) is drawn by the compute
    #: rasteriser instead of as quads; 0 turns that off.
    RASTER_PX = 2.5
    CHUNK_ANALYTIC_PX = 4.0

    #: Screen-space occlusion is **not** done here, and the note is to stop it
    #: being reinvented cheaply. The real answer is cellVIEW's (Le Muzic et
    #: al., 2015): draw what was visible last frame, build a hierarchical depth
    #: from it, test the rest against that, draw the newly visible -- and it
    #: needs the visibility answer where the draws are issued. Two attempts
    #: measured here:
    #:
    #: * reading even an 80x45 depth grid back to Python costs **7 ms median,
    #:   24 ms at p90** -- a stall larger than the cull saves;
    #: * a coverage budget (sort near to far, drop what falls behind several
    #:   screens of accumulated ink) needs no readback and does not work: the
    #:   chunks *nearest* the camera in a dense structure are the ones it sits
    #:   inside, which paint almost nothing, so the budget is spent before the
    #:   visible surface is reached. Measured IoU against the full frame:
    #:   0.00 at three screens, 0.36 at twelve. It deletes the picture.
    #:
    #: The way in is an indirect draw path -- per-chunk draw arguments in a
    #: buffer the GPU writes -- and then the test can live in a compute pass
    #: where the depth already is.
    CHUNK_OCCLUSION_NOTE = "see the comment above; needs indirect draws"

    #: Shade the analytic spheres once per pixel, via a depth pre-pass.
    #: Draw the analytic chunks depth-only first, then shade over that depth.
    #:
    #: **Off, and it used to be on.** The reasoning that put it here was sound
    #: when it was written: an analytic sphere writes `frag_depth`, which turns
    #: off early rejection, so inside a structure hundreds of layers deep every
    #: hidden sphere shaded, and paying for the geometry twice to shade once
    #: was the cheaper half. Occlusion culling and sub-chunk slicing then
    #: removed the hidden layers the pre-pass was amortising, and what is left
    #: is the double rasterisation with nothing to earn it back: measured at
    #: 58.5 ms against 46.5 at 60 A, and **pixel-identical** (mean channel
    #: difference 0.0000, no pixel differing by more than 8 at any of three
    #: distances). An optimisation turned into a pessimisation by a later one.
    #:
    #: ``CHIMOL_CHM_PREPASS=1`` puts it back, because the reasoning returns if
    #: the culling is ever switched off.
    CHUNK_PREPASS = os.environ.get("CHIMOL_CHM_PREPASS", "0") != "0"

    #: Drop container chunks that last frame's depth says are buried.
    #:
    #: On by default, and off with ``CHIMOL_CHM_OCCLUDE=0`` -- worth having as
    #: a switch because it is the one part of the frame that is *predictive*:
    #: it answers this frame's question with last frame's picture, and a
    #: suspicion that something has gone missing is settled by turning it off.
    CHUNK_OCCLUDE = os.environ.get("CHIMOL_CHM_OCCLUDE", "1") != "0"

    #: Slice a chunk into runs and cull them separately once its atoms are
    #: this many pixels across. Below it a chunk has little internal overdraw
    #: to remove and the extra draw calls are pure CPU; above it, the chunk is
    #: most of the frame. ``0`` turns slicing off.
    #: Bead size in pixels above which a near chunk is sliced into Morton runs
    #: and culled run by run.
    #:
    #: This was blamed for box-shaped artefacts and turned off for a while. It
    #: was innocent: the fault was in `chunk_impostor.wgsl`, where a sphere at
    #: or behind the eye got a quad 4x10^19 times its radius and splattered the
    #: frame. Slicing merely changed *whether* that garbage was submitted, so
    #: toggling it moved the artefact and looked like the cause.
    CHUNK_SUBDIVIDE_PX = float(os.environ.get("CHIMOL_CHM_SUBDIVIDE_PX", "3"))

    #: Past this much camera motion since the depth was captured, in tiles,
    #: stop culling against it for a frame rather than widen the margin until
    #: it culls nothing anyway. A jump cut has no useful prediction in the
    #: previous frame at all.
    CHUNK_OCCLUDE_MAX_SLACK = 48.0

    #: Radius, in pixels, for point geometry the builder gave no ``radii`` -- the
    #: `dots` representation and the selection glyphs. Matches the OpenGL
    #: backend's ``pointSize`` default.
    DEFAULT_POINT_RADIUS = 3.0

    @staticmethod
    def _transparency_mode() -> int:
        """`surface.transparency_mode` from the live config: 1 single layer, 2 all."""
        try:
            from ..core.settings.config import _DISPLAY_CONFIG

            section = _DISPLAY_CONFIG.get("surface")
            value = section.get("transparency_mode", 1) if isinstance(section, dict) else 1
            return 1 if int(value) == 1 else 2
        except Exception:  # noqa: BLE001 - a config that cannot be read means the default
            return 1

    @staticmethod
    def pipeline_for(geometry) -> Optional[str]:
        """Which pipeline draws ``geometry``, or ``None`` if nothing does yet.

        Routing by ``kind`` through the registry, so a new builder that emits
        points gets impostors without touching this backend, and a plugin's
        pipeline gets its own kind. ``gauss`` -- the screen-space Gaussian
        surface, two passes of its own -- is answered here so this stays the
        one place that says "what draws this". ``kind == "text"`` is drawn as
        chrome, not by a pipeline.
        """
        if geometry.kind == "gauss":
            return "gauss" if geometry.vertex_count else None
        return PIPELINES.pipeline_for(geometry)

    def point_scale(self, fov: float, height: Optional[float] = None) -> float:
        """Pixels per unit of world radius at unit depth.

        Half the viewport height over ``tan(fov / 2)``, which is the OpenGL
        backend's ``pointScale``: a sphere impostor's radius is a distance in the
        model, so it has to grow as the camera approaches the way a mesh sphere
        does. Kept as a method because the impostor shader needs the same number
        the GL point-sprite path uses, and a second derivation of it is a second
        thing that can disagree.

        Parameters
        ----------
        fov : float
            Vertical field of view in degrees.
        height : float, optional
            Viewport height in pixels; defaults to the whole surface.
        """
        half = np.radians(max(float(fov), 1e-3)) * 0.5
        h = self.height if height is None else float(height)
        return 0.5 * h / max(np.tan(half), 1e-6)

    def render(
        self,
        scene: PackedScene,
        view_state: Sequence[float],
        *,
        background: Sequence[float] = (0.0, 0.0, 0.0),
        two_sided: bool = False,
        lighting: Optional[LightRig] = None,
        depth_cue: Optional[dict] = None,
        target_radius: Optional[float] = None,
        viewport: Optional[Sequence[float]] = None,
        overlay: Optional[np.ndarray] = None,
        chrome: Optional[np.ndarray] = None,
        silhouette: Optional[dict] = None,
        container=None,
        section: Optional[Sequence[float]] = None,
        figure_spec: Optional[dict] = None,
        labels=None,
        label_style: Optional[dict] = None,
        keep_alpha: bool = False,
        stereo: Optional[dict] = None,
        progressive=None,
    ) -> np.ndarray:
        """Render ``scene`` from ``view_state`` and return an ``(h, w, 3)`` uint8 image.

        Parameters
        ----------
        scene : PackedScene
            Already in upload layout; see :mod:`.pack`.
        view_state : sequence of float
            The 18-float PyMOL camera, so this frames identically to the OpenGL
            backend and to the ray tracer.
        background : sequence of float
            Clear colour, linear RGB in ``[0, 1]``.
        two_sided : bool
            Force PyMOL's ``two_sided_lighting`` on for every object. Geometry
            that asks for it in its own ``meta`` gets it regardless -- that is
            how the setting reaches the OpenGL backend, and how a scene that
            sets it ends up looking different from one that does not.
        lighting : LightRig, optional
            The light rig. ``None`` resolves it from the display config, the
            same section the OpenGL backend reads.
        depth_cue : dict, optional
            The ``depth_cue`` display-config section. ``None`` reads the live
            config, which is what makes this match the OpenGL backend by
            default; pass ``{"enabled": False}`` to render without the cue.
        target_radius : float, optional
            Radius the camera is framed on, which is the span the cue is
            measured over. Defaults to the scene's own radius.

        Returns
        -------
        numpy.ndarray
            ``(height, width, 3)`` uint8.
        """
        wgpu = self._wgpu
        colour_tex = self.device.create_texture(
            size=(self.width, self.height, 1),
            format=self.format,
            usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC,
        )
        self.render_into(
            colour_tex.create_view(),
            scene,
            view_state,
            background=background,
            two_sided=two_sided,
            lighting=lighting,
            depth_cue=depth_cue,
            target_radius=target_radius,
            viewport=viewport,
            overlay=overlay,
            chrome=chrome,
            silhouette=silhouette,
            container=container,
            section=section,
            figure_spec=figure_spec,
            labels=labels,
            label_style=label_style,
            stereo=stereo,
            progressive=progressive,
        )
        raw = self.device.queue.read_texture(
            {"texture": colour_tex, "origin": (0, 0, 0)},
            {"bytes_per_row": self.width * 4, "rows_per_image": self.height},
            (self.width, self.height, 1),
        )
        img = np.frombuffer(raw, np.uint8).reshape(self.height, self.width, 4)
        return np.ascontiguousarray(img if keep_alpha else img[..., :3])

    def render_into(self, target_view, scene: PackedScene, view_state: Sequence[float],
                    *, stereo: Optional[dict] = None, progressive=None,
                    **arguments) -> None:
        """Draw ``scene`` into ``target_view``; see :meth:`_render_into_mono`.

        ``stereo`` (``{"mode": "sbs"|"tb"|"anaglyph", "separation",
        "convergence"}``, PRD-128 WP14, the ``camera`` command) draws the two
        eyes with renderers of their own and lays them into the scene column
        (:mod:`chimol.render.stereo_live`); ``None`` or ``mono`` is one view.

        ``progressive`` is the progressive trace's GPU mean
        (:class:`chimol.render.progressive_ray.GpuAccumulator`), laid over the
        scene column after the scene and before the overlays and the chrome.
        """
        from .stereo_live import MODES  # noqa: PLC0415

        if progressive is not None and getattr(progressive, "device", None) is not self.device:
            progressive = None          # another device's buffer cannot be bound here
        if progressive is not None:
            column = arguments.get("viewport")
            if column is None:
                column = (0.0, 0.0, float(self.width), float(self.height))
            progressive = (progressive, tuple(float(v) for v in column))
        self.__dict__["_progressive_draw"] = progressive
        try:
            mode = str((stereo or {}).get("mode", "mono") or "mono").lower()
            if mode not in MODES:
                self._render_into_mono(target_view, scene, view_state, **arguments)
                return
            self._render_stereo(target_view, scene, view_state, mode, stereo, arguments)
        finally:
            self.__dict__.pop("_progressive_draw", None)

    def _render_stereo(self, target_view, scene, view_state, mode, stereo, arguments) -> None:
        """Both eyes, then this renderer's frame around them."""
        from .pack import PackedScene as _Empty  # noqa: PLC0415
        from .stereo_live import LiveStereo, eye_size  # noqa: PLC0415

        live = self.__dict__.get("_live_stereo")
        if live is None:
            live = self.__dict__["_live_stereo"] = LiveStereo(self.device, self.format)
        viewport = arguments.get("viewport")
        if viewport is None:
            viewport = (0.0, 0.0, float(self.width), float(self.height))
        viewport = tuple(float(v) for v in viewport)
        eye_arguments = {key: arguments[key] for key in (
            "background", "two_sided", "lighting", "depth_cue", "target_radius",
            "silhouette", "container", "volume", "section") if key in arguments}
        volumes = list(self.__dict__.get("_volume_views") or [])
        live._ensure(eye_size(mode, viewport[2], viewport[3]))
        for eye in live.eyes:
            eye.set_volumes(volumes)
        views = live.draw_eyes(mode, scene, view_state, viewport,
                               separation=float(stereo.get("separation", 0.0) or 0.0),
                               convergence=float(stereo.get("convergence", 0.0) or 0.0),
                               source=self, **eye_arguments)
        # This renderer's own frame: no scene, no volumes, no container, no
        # outline and no 3-D labels (they belong to one camera) -- the clear,
        # the eyes laid in, the figure overlays and the chrome.
        main = {key: value for key, value in arguments.items()
                if key not in ("container", "volume", "silhouette", "labels")}
        saved = (getattr(self, "antialias", "off"), self.__dict__.get("_volume_views"))
        self.antialias = "off"
        self.__dict__["_volume_views"] = []
        self.__dict__["_stereo_draw"] = (live, mode, views, viewport)
        try:
            self._render_into_mono(target_view, _Empty(), view_state, **main)
        finally:
            self.antialias = saved[0]
            self.__dict__["_volume_views"] = saved[1]
            self.__dict__.pop("_stereo_draw", None)

    def _render_into_mono(
        self,
        target_view,
        scene: PackedScene,
        view_state: Sequence[float],
        *,
        background: Sequence[float] = (0.0, 0.0, 0.0),
        two_sided: bool = False,
        lighting: Optional[LightRig] = None,
        depth_cue: Optional[dict] = None,
        target_radius: Optional[float] = None,
        viewport: Optional[Sequence[float]] = None,
        overlay: Optional[np.ndarray] = None,
        chrome: Optional[np.ndarray] = None,
        silhouette: Optional[dict] = None,
        container=None,
        volume=None,
        section: Optional[Sequence[float]] = None,
        figure_spec: Optional[dict] = None,
        labels=None,
        label_style: Optional[dict] = None,
    ) -> None:
        """Draw ``scene`` into an existing texture view.

        This is the half a window needs. :meth:`render` allocates its own target
        and reads it back; a canvas hands over the texture the compositor is
        about to present, and everything between the two is identical -- which is
        the point, because it means the windowed viewer and the offscreen
        comparison cannot drift into drawing different pictures.

        Parameters
        ----------
        target_view : wgpu.GPUTextureView
            Colour attachment, in :attr:`format`, sized :attr:`width` x
            :attr:`height`.
        viewport : sequence of float, optional
            ``(x, y, width, height)`` in target pixels, for a window that gives
            part of its surface to chrome -- the object panel is a column down
            the right and the sequence strip a band across the top, and the
            molecule belongs *beside* them, not under them. The clear still
            covers the whole attachment, so the reserved area is background
            rather than stale pixels. Defaults to the full target.
        overlay : numpy.ndarray, optional
            ``(height, width, 4)`` uint8 **premultiplied** RGBA, composited over
            the whole target after the scene: the object panel, the sequence
            strip, and eventually labels.
        container : chimol.render.chm.ContainerView, optional
            A `.chm.pto` container drawn into the same pass, after the scene's
            objects: the streaming path, where the vertices come off a mapped
            file a chunk at a time instead of out of a `PackedScene`. It shares
            this frame's camera, lighting and depth buffer, so a container and
            ordinary objects interpenetrate correctly.

        See Also
        --------
        render : the offscreen convenience wrapper, which returns pixels.
        """
        wgpu = self._wgpu
        light = lighting if lighting is not None else resolve_light_rig()
        state = unpack_view_state(view_state)

        vx, vy, vw, vh = (
            (0.0, 0.0, float(self.width), float(self.height))
            if viewport is None
            else tuple(float(v) for v in viewport)
        )
        vw, vh = max(vw, 1.0), max(vh, 1.0)

        anchor = getattr(scene, "center_f64", None)
        if anchor is None:
            anchor = np.asarray(getattr(scene, "center", np.zeros(3)), dtype=np.float64)
        target_rel = np.asarray(state.target, dtype=np.float64) - anchor
        view = view_matrix(state.rotation, target_rel, state.distance, state.shift)
        # The aspect is the *scene column's*, not the surface's: projecting with
        # the full width and then drawing into a narrower viewport stretches the
        # same picture into less room, which is the squashed molecule a panel
        # produces the first time one is added.
        # **The orthoscopic setting, actually applied.** It was carried through
        # the view state (PyMOL encodes it as the sign of slot 17) and then
        # ignored here, so ticking the box changed the saved view and nothing
        # on screen.
        # PRD-128 WP1: an exported image is drawn tile by tile and sample by
        # sample. Each draw is one off-axis window (`post`, a clip-space
        # transform) of a projection built for the *whole* image's aspect.
        export = self.__dict__.get("_export_frame")
        aspect = vw / vh if export is None else float(export["aspect"])
        if getattr(state, "orthoscopic", False):
            proj = orthographic(state.fov, aspect, max(state.near, 1e-3),
                                state.far, state.distance)
        else:
            proj = perspective(state.fov, aspect, max(state.near, 1e-3), state.far)
        if export is not None:
            proj = np.asarray(export["post"], dtype=np.float64) @ proj
        mvp = proj @ view
        # PRD-128 WP7: lights fixed in the scene (`lighting move_with_camera=0`)
        # are given in scene space; every shader reads view space.
        if not getattr(light, "move_with_camera", True):
            turn = np.asarray(view[:3, :3], dtype=np.float64)

            def _to_view(d):
                v = turn @ np.asarray(d, dtype=np.float64)
                return tuple(float(x) for x in v / max(np.linalg.norm(v), 1e-12))

            light = light.replace(light_dir=_to_view(light.light_dir),
                                  fill_dir=_to_view(light.fill_dir))
        cue = depth_cue
        if cue is None:
            from ..core.settings.config import _DISPLAY_CONFIG  # noqa: PLC0415
            cue = _DISPLAY_CONFIG.get("depth_cue") or {}
        cue_colour = cue.get("color") if isinstance(cue, dict) else None
        self.__dict__["_fog_colour"] = (
            tuple(float(c) for c in list(cue_colour)[:3]) if cue_colour is not None else None)
        # Normals need the inverse transpose; the view here is a rigid motion, so
        # its rotation block is orthonormal and the inverse transpose is itself.
        normal_matrix = view.copy()
        normal_matrix[:3, 3] = 0.0

        # The same planes the GL backend uses, from the same rule, fitted around
        # the scene rather than taken from the clipping planes. Leaving the cue
        # out is not a neutral simplification: it fogs towards the *background*,
        # so a missing cue is invisible against black and reads as a much darker
        # model against white -- which is exactly how it was first reported.
        radius = scene.radius if target_radius is None else float(target_radius)
        fog_end, fog_scale = fog_planes(state.distance, radius, depth_cue)

        # The section plane arrives in **world** space (that is where a user
        # puts it: "cut the spine in half at y = 0") and the shaders test in
        # view space, so it is transformed once here rather than per fragment.
        # A plane (n, d) under a rigid transform M becomes (R n, d - n . t')
        # where t' is the world-space camera offset; doing it with the inverse
        # transpose keeps it right if the view ever stops being rigid.
        # Section planes: given in **world** space, which is where a user
        # thinks about them, and moved into view space once here rather than
        # per fragment. Several of them intersect -- one plane is a half-space,
        # and opening a model from two sides needs two.
        clip_plane = []
        object_clip: dict = {}
        for entry, target in _section_rows(section):
            world_n = np.asarray(entry[:3], dtype=np.float64)
            norm = float(np.linalg.norm(world_n))
            if norm <= 1e-12:
                continue
            # Keep where `n . x + d >= 0`, with x in world coordinates.
            world_n, world_d = world_n / norm, float(entry[3]) / norm
            # Geometry is drawn anchor-relative (PRD-103 Phase A), so move the
            # plane into that frame too or the cut lands somewhere else
            # entirely on a structure far from the origin.
            world_d = world_d + float(world_n @ np.asarray(anchor, dtype=np.float64))
            # x_view = R x + t, so n . x + d = (R n) . x_view - (R n) . t + d.
            view_n = view[:3, :3] @ world_n
            row = (float(view_n[0]), float(view_n[1]), float(view_n[2]),
                   world_d - float(view_n @ view[:3, 3]))
            if target is None:
                clip_plane.append(row)
            else:
                object_clip.setdefault(target, []).append(row)
        clip_plane = clip_plane or None
        # PRD-128 WP9: planes that cut one object, and whether cut faces are
        # capped (`section_caps`, read where it is used like `silhouette`).
        self.__dict__["_object_clip"] = object_clip
        try:
            from ..core.settings.config import _DISPLAY_CONFIG  # noqa: PLC0415
            caps_cfg = _DISPLAY_CONFIG.get("section") or {}
            self.__dict__["_section_caps"] = bool(caps_cfg.get("caps", True))
        except Exception:  # noqa: BLE001 - no config: the shipped default
            self.__dict__["_section_caps"] = True

        # Sampleable, because the silhouette pass reads it. A depth attachment
        # cannot be sampled while it is attached, so the outline is a *second*
        # pass -- which is also why the chrome is composited there and not here.
        #
        # Both attachments are kept between frames (see `_scene_attachments`),
        # and at a reduced `render_scale` the colour one is offscreen: the
        # scene is drawn small and stretched over the surface just below,
        # leaving the outline, the overlay and the chrome at full size.
        #
        # The Gaussian *surface* opts out. Its accumulation field is allocated
        # at the surface's size and resolved against this depth buffer, and a
        # render pass whose attachments disagree about their size is a
        # validation error rather than a slightly wrong picture.
        scale = min(max(float(getattr(self, "render_scale", 1.0)), 0.05), 1.0)
        # A **splatted container** opts out for the same reason a Gaussian
        # surface does, and it was not in this test: the field is allocated at
        # the surface's size while the scene is drawn at `render_scale`, so the
        # resolve lands a full-size image over a reduced-size target. Splat
        # mode is slower, so dynamic resolution engages, and then the mismatch
        # *changes with the frame time* -- the picture stops tracking the camera
        # as you rotate or zoom, which is how it was reported.
        if scale < 0.999 and (
            (container is not None
             and (self.CONTAINER_SPLAT
                  or str(container.index.meta.get("profile", "")) == "smlm"))
            or any(self.pipeline_for(o.geometry) == "gauss" for o in scene.objects)
        ):
            scale = 1.0
        # PRD-128 WP6: temporal AA / FXAA. `antialias` is set by the hosts
        # from the `render_mode` preset; an offscreen `render()` leaves it
        # off, so a grab or a test draws one deterministic frame.
        taa = self._temporal_for_frame()
        out_viewport = (vx, vy, vw, vh)
        # PRD-128 WP10: the figure overlays and 3-D labels, laid out for this
        # frame's output (and unjittered) camera.
        self._figure_frame(figure_spec, labels, label_style, mvp=mvp, view=view, proj=proj,
                           viewport=out_viewport, distance=state.distance,
                           anchor=anchor)
        rw, rh, scene_colour_view, depth_tex, depth_attachment_view = \
            self._scene_attachments(scale, offscreen=taa is not None)
        scale = rh / max(self.height, 1)
        if scene_colour_view is not None:
            vx, vy, vw, vh = (v * scale for v in (vx, vy, vw, vh))
            vw, vh = max(vw, 1.0), max(vh, 1.0)
        unjittered_vp = mvp
        if taa is not None:
            volumes_now = bool(self.__dict__.get("_volume_views"))
            jx, jy = taa.begin(
                (tuple(float(v) for v in view_state), out_viewport),
                self._temporal_fingerprint(scene, background, light, section, container,
                                           volumes_now, two_sided, depth_cue),
                (self.width, self.height))
            taa.volatile = container is not None or volumes_now
            if (taa.converged and container is None and not volumes_now):
                # Nothing has changed since the history converged: present
                # it, draw the outline and the chrome, and skip the scene.
                encoder = self.device.create_command_encoder()
                taa.present(encoder, target_view, (self.width, self.height))
                self._finish_frame(encoder, target_view, state, silhouette, overlay,
                                   chrome, depth_tex, (rw, rh), [], None)
                return
            if jx or jy:
                proj = temporal.jittered(proj, (jx, jy), (vw, vh))
                mvp = proj @ view

        # Last frame's tile depths, before anything of this frame is encoded:
        # the map waits on a frame that has usually long finished, and doing it
        # here rather than mid-encode keeps that wait off the critical path.
        occluders, occluder_mvp = (None, None)
        if container is not None and self.CHUNK_OCCLUDE:
            occluders, occluder_mvp = self._hiz_fetch()

        encoder = self.device.create_command_encoder()
        # PRD-128 WP0: a benchmark brackets the frame with GPU timestamps.
        # `None` (every window, every page) costs one attribute read.
        timer = self.__dict__.get("gpu_timer")
        # A frame that raised before its submit left blocks staged; they
        # belong to no draw of this one.
        self._ring_cursor = 0
        for chunk in self._ring_chunks:
            chunk["used"] = 0
        scene_pass = dict(
            color_attachments=[
                {
                    "view": target_view if scene_colour_view is None else scene_colour_view,
                    "clear_value": (*background, 1.0),
                    "load_op": wgpu.LoadOp.clear,
                    "store_op": wgpu.StoreOp.store,
                }
            ],
            depth_stencil_attachment={
                "view": depth_attachment_view,
                "depth_clear_value": 0.0 if CHIMOL_REVERSED_Z else 1.0,
                "depth_load_op": wgpu.LoadOp.clear,
                "depth_store_op": wgpu.StoreOp.store,
            },
        )
        if timer is not None:
            scene_pass["timestamp_writes"] = timer.pass_writes()
        keep = []  # buffers must outlive the pass

        def _opacity(obj) -> float:
            return 1.0 if obj.material is None else float(obj.material.opacity)

        # From the viewport's height, not the surface's: a pixel size is a
        # fraction of what is actually drawn into.
        point_scale = self.point_scale(
            state.fov, height=vh if export is None else float(export["height"]))

        def _mode(obj) -> str:
            if obj.render_mode == "overlay":
                return "overlay"
            if _opacity(obj) < 1.0 or obj.render_mode == "transparent":
                return "blend"
            return "opaque"

        # Opaque, then transparent, then overlays. Blending is order-dependent:
        # drawing a translucent surface before the geometry behind it composites
        # it against the background instead of against what it should veil. An
        # overlay ignores depth entirely, so it has to be last or it would be
        # painted over by whatever came after it.
        _ORDER = {"opaque": 0, "blend": 1, "overlay": 2}
        drawable = [(o, k) for o in scene.objects if (k := self.pipeline_for(o.geometry))]
        # The Gaussian surface is not part of this pass at all: it accumulates
        # into its own target and is resolved over the frame afterwards.
        gauss_objects = [pair for pair in drawable if pair[1] == "gauss"]
        drawable = [pair for pair in drawable if pair[1] != "gauss"]
        ordered = sorted(drawable, key=lambda pair: _ORDER[_mode(pair[0])])

        # Single-layer transparency: a translucent indexed mesh is drawn
        # twice, depth first. Only meshes -- impostors and lines are not
        # closed shells with an inside to hide.
        single_layer = self._transparency_mode() == 1
        passes: list[tuple[object, str, str]] = []
        for obj, kind in ordered:
            mode = _mode(obj)
            spec = PIPELINES.get(kind)
            if single_layer and mode == "blend" and spec is not None and spec.closed:
                passes.append((obj, kind, "prepass"))
            passes.append((obj, kind, mode))

        # PRD-128 WP2: the selection halo. Its mask is drawn after the scene
        # pass (below) and the halo itself after the temporal resolve; with
        # `selection_indicator halo` the square markers are not drawn at all.
        indicator, halo_width, halo_colour = halo.settings()
        halo_selected = (halo.selected_positions(scene)
                         if indicator in ("halo", "both") else None)
        if indicator == "halo":
            passes = [entry for entry in passes if not halo.is_marker(entry[0])]

        current = None
        slot_index = 0
        # Instanced geometry of a kind with no storage-buffer pipeline of its
        # own (impostors, cylinders, lines) is drawn once per copy with the
        # copy's transform folded into the view -- N draw calls, one upload.
        # Meshes take `mesh_instanced` (one draw call) instead.
        expanded: list[tuple[object, str, str, np.ndarray | None]] = []
        for obj, kind, mode in passes:
            geom = obj.geometry
            spec = PIPELINES.get(kind)
            copies = getattr(geom, "instance_transforms", None)
            if copies is not None and (spec is None or spec.draw.mode != "instanced_indexed") and kind != "impostor_instanced":
                for m in copies:
                    expanded.append((obj, kind, mode, np.asarray(m, dtype=float)))
            else:
                expanded.append((obj, kind, mode, None))
        # PRD-128 WP4: large opaque impostor objects are culled on the GPU.
        # Phase 1 (frustum + last frame's pyramid) is a compute pass that must
        # run before the scene pass; see `render/gpu_cull.py`.
        culled: dict = {}
        # PRD-129 N1: objects drawn through their Nanite hierarchy -- the
        # extended geometry (every level's spheres as rows) by object id.
        lod_geoms: dict = {}
        cull_size = (rw, rh)
        cull_viewport = (vx, vy, vw, vh)
        if gpu_cull.ENABLED and any(
            c is None and gpu_cull.eligible(o.geometry, k, m) for o, k, m, c in expanded
        ):
            culler = self._gpu_culler()
            culler.begin_frame(cull_size, (self.width, self.height))
            cut = None
            for obj, kind, mode, copy_m in expanded:
                geom = obj.geometry
                if copy_m is not None or id(obj) in culled or not gpu_cull.eligible(geom, kind, mode):
                    continue
                hierarchy = None
                if nanite_lod.eligible(geom, kind, mode):
                    if cut is None:
                        # The surface's pixels, not the render target's: a
                        # level that followed `render_scale` would swap
                        # whenever the camera starts and stops (the
                        # container's rule, PRD-128 WP4).
                        eye, px_scale, ortho = nanite_lod.camera(view, proj, out_viewport[3])
                        cut = (eye, px_scale, ortho, self._nanite_tau())
                    extended, lod_tree = self._nanite_geometry(geom)
                    # Not slower where it cannot help: when no coarse cluster
                    # of any copy can pass the cut this frame, the cut is the
                    # leaves -- WP4's own path, with no hierarchy to test.
                    if nanite_lod.coarsens(lod_tree, geom, cut):
                        geom, hierarchy = extended, lod_tree
                    else:
                        self.stats.count("nanite_skipped", 1)
                sig = self._geometry_signature(geom, kind)
                if kind == "impostor_instanced":
                    # The placements and the prototype's atoms are already in
                    # storage buffers; the cull writes surviving ids.
                    self._instance_points_group(geom)
                    inst_buffer = self._instance_points_buffers(geom)[0]
                    culled[id(obj)] = culler.phase1(
                        encoder, sig, geom, inst_buffer, 0, mvp, cull_viewport, cull_size,
                        6, copies=int(geom.instance_count), hierarchy=hierarchy, cut=cut)
                    if hierarchy is not None:
                        lod_geoms[id(obj)] = geom
                    continue
                if self._cull_clip(geom, mvp):
                    continue
                vbo = self._vertex_buffer(geom, kind)
                row_bytes = int(self._vertex_cache[sig][2]) // max(int(geom.vertex_count), 1)
                culled[id(obj)] = culler.phase1(
                    encoder, sig, geom, vbo, row_bytes, mvp, cull_viewport, cull_size,
                    PIPELINES.get(kind).draw.vertices_per_instance,
                    hierarchy=hierarchy, cut=cut)
                if hierarchy is not None:
                    lod_geoms[id(obj)] = geom
            if lod_geoms:
                self._nanite_controller().note_frame(time.perf_counter())
                self.stats.count("nanite_objects", len(lod_geoms))
        # PRD-129 N3: large opaque meshes drawn from their cluster DAG -- the
        # cut and the frustum cull per cluster on the GPU, one indirect draw.
        mesh_culled: dict = {}
        if any(c is None and nanite_meshes.eligible(o.geometry, k, m) for o, k, m, c in expanded):
            mesh_cut = None
            for obj, kind, mode, copy_m in expanded:
                if (copy_m is not None or id(obj) in mesh_culled
                        or not nanite_meshes.eligible(obj.geometry, kind, mode)
                        or self._cull_clip(obj.geometry, mvp)):
                    continue
                if mesh_cut is None:
                    eye, px_scale, ortho = nanite_lod.camera(view, proj, out_viewport[3])
                    mesh_cut = (eye, px_scale, ortho, self._nanite_tau())
                dag_geom, dag = self._mesh_dag(obj.geometry, mesh_cut)
                mesh_culled[id(obj)] = self._mesh_culler().cull(
                    encoder, self._geometry_signature(obj.geometry, "mesh_dag"), dag, mvp,
                    mesh_cut)
                lod_geoms[id(obj)] = dag_geom
            if mesh_culled:
                self._nanite_controller().note_frame(time.perf_counter())
                self.stats.count("nanite_meshes", len(mesh_culled))
        # PRD-128 WP4: the streamed container's cut is planned here, before
        # any pass, so the pooled path can cull its clusters in a compute pass
        # ahead of the scene pass (`render/chunk_pool.py`). `pooled` is None
        # when the pool cannot take this frame: it is then drawn per chunk.
        smlm_container = (container is not None
                          and str(container.index.meta.get("profile", ""))
                          == "smlm")
        container_plan = pooled = None
        if container is not None and not self.CONTAINER_SPLAT and not smlm_container:
            container_plan = self._container_plan(
                container, scene_anchor=anchor, mvp=mvp, view=view,
                point_scale=point_scale, lod_scale=point_scale / max(scale, 1e-6),
                occluders=occluders, occluder_mvp=occluder_mvp, section=section)
            if chunk_pool.wants(container_plan):
                pooled = self._chunk_pool().prepare(
                    encoder, container, container_plan, mvp=mvp, view=view, proj=proj,
                    viewport=(vx, vy, vw, vh), size=(rw, rh),
                    capacity=(self.width, self.height), reversed_z=CHIMOL_REVERSED_Z,
                    scene_anchor=anchor, prepass=self.CHUNK_PREPASS)
        # PRD-128 WP2: large opaque sphere objects go through the visibility
        # buffer -- ids and depth first, one shading per pixel second -- and
        # the forward scene pass then draws everything else over that.
        vis_entries: list = []
        vis_binds: dict = {}
        if visbuffer.ENABLED:
            # Spheres first: whether any take the buffer decides whether the
            # cylinders join them (`visbuffer.CYLINDERS`).
            vis_spheres = any(visbuffer.eligible(o.geometry, k, m, c)
                              for o, k, m, c in expanded if k == "impostor")
            for obj, kind, mode, copy_m in expanded:
                if (len(vis_entries) >= visbuffer.MAX_OBJECTS
                        or id(obj) in vis_binds
                        or not visbuffer.eligible(obj.geometry, kind, mode, copy_m,
                                                  spheres=vis_spheres)):
                    continue
                if id(obj) not in culled and self._cull_clip(obj.geometry, mvp):
                    continue
                geom = obj.geometry
                _ubo, bind = self._uniform_slot(slot_index, self._uniforms(
                    mvp, view, proj, normal_matrix, fog_end, fog_scale, background,
                    two_sided or bool(geom.meta.get("two_sided", False)),
                    _opacity(obj), point_scale,
                    bool(geom.meta.get("world_radius", False)), self._object_rig(light, obj),
                    unlit=bool(geom.meta.get("unlit", False)),
                    clip_plane=self._clip_for(obj, clip_plane),
                    vis_base=visbuffer.vis_base(len(vis_entries)),
                ))
                slot_index += 1
                vis_binds[id(obj)] = bind
                vis_entries.append((obj, kind))
        if vis_entries:
            vb = self._visbuffer()
            vis_pass = dict(
                color_attachments=[{
                    "view": vb.ids_view(), "clear_value": (0, 0, 0, 0),
                    "load_op": wgpu.LoadOp.clear, "store_op": wgpu.StoreOp.store,
                }],
                depth_stencil_attachment=dict(scene_pass["depth_stencil_attachment"]),
            )
            writes = scene_pass.get("timestamp_writes")
            if writes:
                writes = dict(writes)
                vis_pass["timestamp_writes"] = {
                    "query_set": writes["query_set"],
                    "beginning_of_pass_write_index": writes.pop("beginning_of_pass_write_index"),
                }
                scene_pass["timestamp_writes"] = writes
            vp_pass = encoder.begin_render_pass(**vis_pass)
            vp_pass.set_viewport(vx, vy, vw, vh, 0.0, 1.0)
            rows = []
            for obj, kind in vis_entries:
                vp_pass.set_pipeline(vb.pipelines(kind)[0])
                bind = vis_binds[id(obj)]
                vp_pass.set_bind_group(0, bind[0], [bind[1]])
                cull_state = culled.get(id(obj))
                if cull_state is not None:
                    vp_pass.set_vertex_buffer(0, cull_state["out"][0])
                    vp_pass.draw_indirect(cull_state["args"][0], 0)
                    rows.append((cull_state["out"][0], cull_state["out"][1]))
                else:
                    vbo = self._vertex_buffer(obj.geometry, kind)
                    vp_pass.set_vertex_buffer(0, vbo)
                    count = PIPELINES.get(kind).draw.instance_count(obj.geometry)
                    vp_pass.draw(6, count, 0, 0)
                    rows.append((vbo, vbo))
                self.stats.count("vis_objects", 1)
            vp_pass.end()
            # Shade each visible pixel once, into the colour the forward pass
            # will then load (it no longer clears it).
            vb.frame_uniform((vx, vy, vw, vh))
            colour_view = target_view if scene_colour_view is None else scene_colour_view
            rs_pass = encoder.begin_render_pass(color_attachments=[{
                "view": colour_view, "clear_value": (*background, 1.0),
                "load_op": wgpu.LoadOp.clear, "store_op": wgpu.StoreOp.store,
            }])
            rs_pass.set_viewport(vx, vy, vw, vh, 0.0, 1.0)
            for (obj, kind), (rows_a, rows_b) in zip(vis_entries, rows):
                rs_pass.set_pipeline(vb.pipelines(kind)[1])
                bind = vis_binds[id(obj)]
                rs_pass.set_bind_group(0, bind[0], [bind[1]])
                rs_pass.set_bind_group(1, vb.resolve_group(rows_a, rows_b))
                rs_pass.draw(3, 1, 0, 0)
            rs_pass.end()
            scene_pass["color_attachments"] = [dict(scene_pass["color_attachments"][0],
                                                    load_op=wgpu.LoadOp.load)]
            scene_pass["depth_stencil_attachment"] = dict(
                scene_pass["depth_stencil_attachment"], depth_load_op=wgpu.LoadOp.load)

        # With culling the scene pass is two render passes around the
        # pyramid and phase 2; a benchmark's stamps then bracket both.
        stamp_end = None
        if (culled or pooled is not None) and scene_pass.get("timestamp_writes"):
            writes = dict(scene_pass["timestamp_writes"])
            stamp_end = {"query_set": writes["query_set"],
                         "end_of_pass_write_index": writes.pop("end_of_pass_write_index")}
            scene_pass["timestamp_writes"] = (
                writes if "beginning_of_pass_write_index" in writes else None)
        rp = encoder.begin_render_pass(**scene_pass)
        rp.set_viewport(vx, vy, vw, vh, 0.0, 1.0)
        pending: list = []   # (state, bind, pipeline) waiting for phase 2

        def finish_culling(rp):
            """End the opaque segment, run phase 2, continue in a fresh pass."""
            rp.end()
            culler = self._gpu_culler()
            culler.build_pyramid(encoder, depth_tex, cull_size)
            for cull_state, _bind, _pipeline in pending:
                culler.phase2(encoder, cull_state)
            resume = dict(
                color_attachments=[{
                    "view": target_view if scene_colour_view is None else scene_colour_view,
                    "load_op": wgpu.LoadOp.load,
                    "store_op": wgpu.StoreOp.store,
                }],
                depth_stencil_attachment={
                    "view": depth_attachment_view,
                    "depth_load_op": wgpu.LoadOp.load,
                    "depth_store_op": wgpu.StoreOp.store,
                },
            )
            if stamp_end is not None and pooled is None:
                resume["timestamp_writes"] = stamp_end
            rp = encoder.begin_render_pass(**resume)
            rp.set_viewport(vx, vy, vw, vh, 0.0, 1.0)
            for cull_state, bind, pipeline in pending:
                rp.set_pipeline(pipeline)
                rp.set_bind_group(0, bind[0], [bind[1]])
                if cull_state["instanced"]:
                    rp.set_bind_group(1, self._culled_instance_group(cull_state, 1))
                else:
                    rp.set_vertex_buffer(0, cull_state["out"][1])
                rp.draw_indirect(cull_state["args"][1], 0)
            culler.end_frame(mvp, cull_viewport, cull_size)
            pending.clear()
            return rp

        # PRD-128 WP8: `transparency_mode 2` is weighted blended OIT. The
        # translucent meshes, spheres and sticks are collected here and drawn
        # into their own targets when the overlays begin (or after the last
        # object); see `render/oit.py` and `_draw_oit`.
        oit_on = self._transparency_mode() == 2
        oit_entries: list = []
        oit_state = {"done": False}

        def finish_oit(rp):
            rp.end()
            self._draw_oit(
                encoder, oit_entries,
                target_view if scene_colour_view is None else scene_colour_view,
                depth_attachment_view, (vx, vy, vw, vh), mvp=mvp, view=view, proj=proj,
                normal_matrix=normal_matrix, fog_end=fog_end, fog_scale=fog_scale,
                background=background, two_sided=two_sided, point_scale=point_scale,
                light=light, clip_plane=clip_plane,
                depth_scale=1.0 / max(float(state.distance) + float(radius), 1e-6))
            oit_state["done"] = True
            resume = dict(
                color_attachments=[{
                    "view": target_view if scene_colour_view is None else scene_colour_view,
                    "load_op": wgpu.LoadOp.load, "store_op": wgpu.StoreOp.store}],
                depth_stencil_attachment={
                    "view": depth_attachment_view,
                    "depth_load_op": wgpu.LoadOp.load, "depth_store_op": wgpu.StoreOp.store})
            again = encoder.begin_render_pass(**resume)
            again.set_viewport(vx, vy, vw, vh, 0.0, 1.0)
            return again

        # PRD-129 G2: runs of plain opaque draws of many small objects go
        # through one recorded render bundle with vectorised uniforms and
        # frustum test (`render/static_batch.py`). `batch_runs` maps a run's
        # first index in `expanded` to its entries.
        batch_runs: dict = {}
        if static_batch.ENABLED and len(expanded) >= static_batch.MIN_OBJECTS:
            batch_runs = self._static_runs(expanded, {**culled, **mesh_culled}, vis_binds,
                                           clip_plane)
        batch_skip = -1
        for index, (obj, kind, mode, copy_m) in enumerate(expanded):
            if index <= batch_skip:
                continue
            run_entries = batch_runs.get(index)
            if run_entries is not None:
                batch_skip = index + len(run_entries) - 1
                template = np.frombuffer(self._uniforms(
                    mvp, view, proj, normal_matrix, fog_end, fog_scale, background,
                    two_sided, 1.0, point_scale, False, light,
                    clip_plane=clip_plane), dtype=np.float32)
                self._static_batches().draw(
                    self, rp, run_entries, mvp=mvp, template=template,
                    two_sided=two_sided)
                current = None   # executeBundles resets the pass's state
                continue
            geom = obj.geometry
            if copy_m is None and id(obj) in lod_geoms:
                # Drawn from the extended geometry's rows (PRD-129 N1).
                geom = lod_geoms[id(obj)]
            if pending and mode != "opaque":
                rp = finish_culling(rp)
                current = None
            if oit_entries and mode == "overlay" and not oit_state["done"]:
                rp = finish_oit(rp)
                current = None
            if oit_on and mode == "blend" and copy_m is None and kind in oit.OIT_KINDS:
                oit_entries.append((obj, kind))
                continue
            if copy_m is None and id(obj) in vis_binds:
                # Drawn and shaded by the visibility buffer; only a culled
                # object's phase 2 is left, forward, after the opaque segment.
                cull_state = culled.get(id(obj))
                if cull_state is not None and mode == "opaque":
                    pending.append((cull_state, vis_binds[id(obj)], self._pipeline(kind, mode)))
                continue
            opacity = _opacity(obj)
            pipe_kind = kind
            # PRD-128 WP9: a closed mesh under a section gets its cut capped
            # (`mesh_capped`, which writes depth; nothing else pays for it).
            if (kind == "mesh" and mode in ("opaque", "blend")
                    and self.__dict__.get("_section_caps")
                    and self._clip_for(obj, clip_plane)):
                pipe_kind = "mesh_capped"
            pipeline = self._pipeline(pipe_kind, mode)
            if pipeline is not current:
                rp.set_pipeline(pipeline)
                current = pipeline

            if copy_m is None:
                mvp_i, view_i, normal_i = mvp, view, normal_matrix
            else:
                view_i = view @ copy_m
                mvp_i = proj @ view_i
                normal_i = view_i.copy()
                normal_i[:3, 3] = 0.0

            rule = PIPELINES.get(kind).draw
            # Off-frustum cull. `instanced_indexed` and `impostor_instanced` are left
            # alone: their copies live in a storage buffer bound at group 1 and
            # the expanded loop folded nothing into `mvp_i`, so the base box
            # through `mvp_i` would not bound what the shader actually draws.
            # Every other draw -- whole-object impostors/lines/meshes, and the
            # per-copy entries where `mvp_i` already carries the copy -- is
            # provably invisible when its projected AABB clears the viewport,
            # so the draw (and its vertex-upload) is skipped.
            if rule.mode != "instanced_indexed" and kind != "impostor_instanced" and self._cull_clip(geom, mvp_i):
                continue

            vbo = self._vertex_buffer(geom, kind) if PIPELINES.get(kind).attributes else self._dummy_buffer()
            mesh_encode = None
            if kind in ("mesh", "mesh_instanced"):
                sig = self._geometry_signature(geom, kind)
                mesh_encode = self._mesh_encode.get(sig)
            elif kind == "impostor_instanced":
                mesh_encode = (np.array([float(geom.positions.shape[0]), 0.0, 0.0]), 0.0)
            ubo, bind = self._uniform_slot(
                slot_index,
                self._uniforms(
                    mvp_i, view_i, proj, normal_i, fog_end, fog_scale,
                    background,
                    # Per object, as in GL: `two_sided_lighting` reaches the
                    # renderer as geometry metadata, because it is the flat
                    # nucleic base plates and the translucent shells that need
                    # it and not the whole frame. Taking it as one flag for the
                    # scene made the `two_sided_on` baseline compare identical
                    # to the one without it -- a row that could only ever pass.
                    two_sided or bool(geom.meta.get("two_sided", False)),
                    opacity, point_scale,
                    bool(geom.meta.get("world_radius", False)), self._object_rig(light, obj),
                    unlit=bool(geom.meta.get("unlit", False)),
                    mesh_encode=mesh_encode,
                    clip_plane=self._clip_for(obj, clip_plane),
                    chunk_range=(self._wide_line_range(geom, vw, vh, out_viewport)
                                 if kind == "line_wide" else (0.0, 0.0, 1.0, 0.0)),
                ),
            )
            slot_index += 1
            rp.set_bind_group(0, bind[0], [bind[1]])
            rp.set_vertex_buffer(0, vbo)

            mesh_state = mesh_culled.get(id(obj)) if copy_m is None else None
            if mesh_state is not None:
                # PRD-129 N3: the clusters the GPU kept, one indirect draw.
                rp.set_index_buffer(mesh_state["dst"], wgpu.IndexFormat.uint32)
                rp.draw_indexed_indirect(mesh_state["args"], 0)
                self.stats.draw(kind, 1, 0)
                continue

            cull_state = culled.get(id(obj)) if copy_m is None and mode == "opaque" else None
            if cull_state is not None:
                # One indirect draw of the rows phase 1 kept; the count never
                # left the GPU. Phase 2's draw follows the opaque segment.
                if cull_state["instanced"]:
                    pipeline = self._pipeline("impostor_instanced_culled", "opaque")
                    rp.set_pipeline(pipeline)
                    current = pipeline
                    rp.set_bind_group(1, self._culled_instance_group(cull_state, 0))
                else:
                    rp.set_vertex_buffer(0, cull_state["out"][0])
                rp.draw_indirect(cull_state["args"][0], 0)
                pending.append((cull_state, bind, pipeline))
                self.stats.draw(kind, 0, PIPELINES.get(kind).draw.vertices_per_instance)
                self.stats.count("gpu_culled_objects", 1)
                continue

            if kind == "impostor_instanced":
                rp.set_bind_group(1, self._instance_points_group(geom))
                total_instances = int(getattr(geom, "instance_count", 1) * geom.vertex_count)
                rp.draw(6, total_instances, 0, 0)
                self.stats.draw(kind, total_instances, 6)
                continue

            if kind == "line_wide":
                self._draw_wide_lines(rp, geom, vbo, rule, mode, vw, out_viewport,
                                      bool(self._clip_for(obj, clip_plane)))
                current = None
                continue
            if rule.mode == "instanced":
                # Vertices derived from the index, one instance per primitive
                # (six for a sphere impostor: two triangles per atom against
                # the ~270 a tessellated sphere costs). No index buffer and no
                # per-corner vertex buffer -- the quad is a function of
                # `vertex_index`.
                instances = rule.instance_count(geom)
                if (
                    os.environ.get("CHIMOL_STREAM", "0").startswith("2")
                    and geom.cluster is not None
                    and instances > 1
                ):
                    # LOD streaming: coarse impostor per visible non-fine
                    # cluster, plus the fine (resident) clusters' members from
                    # a compact, uploaded-on-change buffer. See render/stream.py.
                    (detail_vbo, detail_count, coarse_vbo, coarse_count) = self._stream_buffers(geom, mvp_i, point_scale)
                    if coarse_count:
                        rp.set_vertex_buffer(0, coarse_vbo)
                        rp.draw(rule.vertices_per_instance, coarse_count, 0, 0)
                        self.stats.draw(kind, coarse_count, rule.vertices_per_instance)
                    if detail_count:
                        rp.set_vertex_buffer(0, detail_vbo)
                        rp.draw(rule.vertices_per_instance, detail_count, 0, 0)
                        self.stats.draw(kind, detail_count, rule.vertices_per_instance)
                elif (
                    os.environ.get("CHIMOL_CULL", "1").startswith("2")
                    and geom.cluster is not None
                    and instances > 1
                ):
                    # Per-cluster culling: draw only the visible runs, each as
                    # an instance slice of the cached buffer. The whole object
                    # passed ``_cull_clip`` above, so at least one run is
                    # visible and no slice arithmetic can misalign the cache.
                    total_drawn = 0
                    runs = self._visible_runs(geom, mvp_i)
                    if not runs:
                        runs = [(0, instances)]
                    for first, count in runs:
                        rp.draw(rule.vertices_per_instance, count, 0, first)
                        total_drawn += count
                        self.stats.draw(kind, count, rule.vertices_per_instance)
                else:
                    rp.draw(rule.vertices_per_instance, instances, 0, 0)
                    self.stats.draw(kind, instances, rule.vertices_per_instance)
                continue
            if rule.mode == "vertex_list":
                # An indexed line list was expanded to pairs when the buffer
                # was packed; the draw count has to follow the same rule.
                count = rule.vertex_count(geom)
                rp.draw(count, 1, 0, 0)
                self.stats.draw(kind, 1, count)
                continue

            ibo = self._index_buffer(geom)
            rp.set_index_buffer(ibo, wgpu.IndexFormat.uint32)
            if rule.mode == "instanced_indexed":
                # The gigastructure seam: one upload, N copies from a storage
                # buffer of transforms bound at group 1.
                rp.set_bind_group(1, self._instance_group(geom))
                instances = rule.instance_count(geom)
                rp.draw_indexed(int(geom.indices.size), instances, 0, 0, 0)
                self.stats.draw(kind, instances, int(geom.indices.size))
                continue
            rp.draw_indexed(int(geom.indices.size), 1, 0, 0, 0)
            self.stats.draw(kind, 1, int(geom.indices.size))

        if pending:
            rp = finish_culling(rp)
        if oit_entries and not oit_state["done"]:
            rp = finish_oit(rp)

        # The `.tomo.pto` volumes (PRD-126 WP3: N side by side): the slices
        # draw here, blended against the depth the opaque objects left --
        # drawn before the atom container so structures overlay the data
        # they came from. The ray tiles (MIP / composite) cannot draw
        # inline: their result is only correct when N tiles along one ray
        # are reduced together, so they are recorded here and marched into
        # the accumulation after this pass ends -- one accumulation per
        # volume, in list order (the later volumes veil the earlier ones).
        volumes = list(self.__dict__.get("_volume_views") or [])
        volume_rays: list = []
        for volume in volumes:
            per_volume: list = []
            slot_index = self._draw_volume(
                rp, volume, scene_anchor=anchor, mvp=mvp, view_m=view,
                proj=proj, fog_end=fog_end, fog_scale=fog_scale,
                background=background, two_sided=two_sided,
                point_scale=point_scale, light=light, clip_plane=clip_plane,
                slot_index=slot_index, ray_draws=per_volume,
            )
            if per_volume:
                volume_rays.append((volume, per_volume))

        # An SMLM container never draws as spheres: its leaves *are* Gaussians
        # and join the additive field below, whatever the env says
        # (`smlm_container`, decided above with the plan).

        # The streaming half of the frame: whatever of the container is visible,
        # at the coarsest level that still looks right. Same pass, same depth
        # buffer, so it sorts against the objects above rather than over them.
        #
        # Unless it is being splatted -- then it was accumulated into the field
        # before this pass began and is resolved over it after, and drawing it
        # here as well would draw it twice.
        if pooled is not None:
            def resume_pass():
                resume = dict(
                    color_attachments=[{
                        "view": target_view if scene_colour_view is None else scene_colour_view,
                        "load_op": wgpu.LoadOp.load,
                        "store_op": wgpu.StoreOp.store,
                    }],
                    depth_stencil_attachment={
                        "view": depth_attachment_view,
                        "depth_load_op": wgpu.LoadOp.load,
                        "depth_store_op": wgpu.StoreOp.store,
                    },
                )
                if stamp_end is not None:
                    resume["timestamp_writes"] = stamp_end
                again = encoder.begin_render_pass(**resume)
                again.set_viewport(vx, vy, vw, vh, 0.0, 1.0)
                return again

            rp = self._draw_container_pooled(
                encoder, rp, pooled, resume_pass, depth_tex, mvp=mvp, view=view,
                proj=proj, normal_matrix=normal_matrix, fog_end=fog_end,
                fog_scale=fog_scale, background=background, two_sided=two_sided,
                point_scale=point_scale, light=light, clip_plane=clip_plane)
        elif container_plan is not None:
            slot_index = self._draw_container(
                rp, container, scene_anchor=anchor, mvp=mvp, view=view, proj=proj,
                normal_matrix=normal_matrix, fog_end=fog_end, fog_scale=fog_scale,
                background=background, two_sided=two_sided,
                point_scale=point_scale, light=light, slot_index=slot_index,
                lod_scale=point_scale / max(scale, 1e-6),
                occluders=occluders, occluder_mvp=occluder_mvp,
                clip_plane=clip_plane, section=section, plan=container_plan,
            )

        rp.end()

        self.__dict__["_halo_draw"] = None
        if halo_selected is not None:
            slot_index = self._draw_halo_mask(
                encoder, expanded, halo_selected, depth_attachment_view,
                (vx, vy, vw, vh), mvp=mvp, view=view, proj=proj,
                normal_matrix=normal_matrix, fog_end=fog_end, fog_scale=fog_scale,
                background=background, two_sided=two_sided, point_scale=point_scale,
                light=light, clip_plane=clip_plane, slot_index=slot_index)
            if self.__dict__["_halo_state"].live:
                self.__dict__["_halo_draw"] = (halo_width, halo_colour)

        # The depth this frame just wrote, reduced to tiles and staged for the
        # next one to cull against. Only when a container is streaming: nothing
        # else in the frame asks the question, and the reduction is not free.
        def capture_hiz() -> None:
            if (
                container is not None and self.CHUNK_OCCLUDE
                and self.__dict__.get("_chunk_last_count", 0) >= self.HIZ_MIN_CHUNKS
            ):
                self._hiz_capture(encoder, depth_attachment_view, (rw, rh), mvp)

        # **After the resolve in splat mode.** The scene pass does not draw the
        # container then -- the field does, and the resolve is what puts its
        # depth in the buffer. Capturing here would have reduced an empty
        # depth buffer to tiles, handed the next frame an occluder that
        # occludes nothing, and left the splat path drawing every row of every
        # chunk: 1.29M against the sphere path's 62k on the same frame.
        if container is None or not (self.CONTAINER_SPLAT or smlm_container):
            capture_hiz()

        # The volume's ray tiles: march into the accumulation target, then
        # composite once over the colour this frame just wrote (PRD-126
        # WP1 -- the exact whole-volume maximum / ordered composite).
        for volume, ray_draws in volume_rays:
            slot_index = self._draw_volume_rays(
                encoder, volume, ray_draws,
                colour_view=(target_view if scene_colour_view is None
                             else scene_colour_view),
                depth_view=depth_attachment_view, size=(rw, rh),
                viewport=(vx, vy, vw, vh), slot_index=slot_index,
                mvp=mvp, view_m=view, proj=proj, light=light,
                background=background, fog_end=fog_end,
                fog_scale=fog_scale, two_sided=two_sided,
                point_scale=point_scale, clip_plane=clip_plane,
            )

        # -- the Gaussian surface: accumulate, then resolve over the frame ----
        gauss_field = None
        gauss_uniforms = None
        field_max_view = None
        # **Splat mode**: the container joins the accumulation instead of the
        # scene pass. Its chunks then compose rather than compete, which is
        # what makes a level change a dissolve. See `chunk_splat.wgsl`.
        # An SMLM container always takes it: a localization cloud is a sum of
        # Gaussians, and composing is the only honest way to draw one.
        splat_container = (container if container is not None
                           and (self.CONTAINER_SPLAT or smlm_container)
                           else None)
        if gauss_objects or splat_container is not None:
            settings = {}
            if gauss_objects:
                settings = dict(gauss_objects[0][0].geometry.meta.get("gauss", {}))
            # Scene-level values, not the last object's: `opacity` and the
            # rest are per-draw locals in the loop above, and reading them here
            # is reading whatever the final object happened to set.
            tuning = getattr(self, "SPLAT_GAUSS", None)
            if smlm_container:
                # The data cloud's uniforms: the field shader needs no decay
                # (the gaussian falloff is in the shader, honestly
                # `exp(-q^2/2)`), the resolve reads (saturation scale as a
                # fraction of the field's own maximum, opacity, contrast in
                # `gauss.w`): a single emitter lands dim, a dense cluster
                # saturates. This must precede generic SPLAT_GAUSS tuning:
                # that class-level tuple is always present and used to make
                # this branch unreachable, forcing surface opacity 1.0 onto
                # every localization image.
                if tuning and len(tuning) > 3:
                    # A four-value tuple is an explicit SMLM exposure override
                    # used by render tests and diagnostics: saturation scale,
                    # opacity and contrast all matter there.  The normal
                    # three-value surface tuple is not such an override.
                    settings = {"decay": tuning[0], "iso": tuning[1],
                                "opacity": tuning[2]}
                    self.__dict__["_smlm_contrast"] = float(tuning[3])
                else:
                    settings = {"decay": 0.5, "iso": 0.40, "opacity": 0.45}
            elif tuning and splat_container is not None:
                settings = {"decay": tuning[0], "iso": tuning[1],
                            "opacity": tuning[2]}
                if len(tuning) > 3:
                    self.__dict__["_smlm_contrast"] = float(tuning[3])
            # The field first: it settles how large it is, and the focal the
            # resolve differentiates with is the *field's*, not the frame's.
            # A localization cloud is smooth by construction, so its field
            # runs at half resolution -- twice the fill rate for splats that
            # are several texels wide, and the resolve's linear sampling
            # gives the smoothing a density field wants anyway.
            if smlm_container:
                self.__dict__["_gauss_field_hint"] = 0.5
            gauss_field = self._gauss_field_view(encoder)
            self.__dict__.pop("_gauss_field_hint", None)
            field_scale = self.__dict__.get("_gauss_field_scale", (1.0, 1.0))[1]
            # w = the depth normalisation for the surface resolve; the data
            # resolve reads it as its contrast instead (see `fs_smlm`).
            fourth = (float(self.__dict__.pop("_smlm_contrast", 2.4))
                      if smlm_container else
                      1.0 / max(float(target_radius or scene.radius or 1.0)
                                * 4.0, 1e-6))
            gauss_uniforms = self._uniforms(
                mvp, view, proj, normal_matrix, fog_end, fog_scale, background,
                two_sided, 1.0, point_scale * field_scale, True, light,
                gauss=(
                    float(settings.get("decay", 2.0)),
                    float(settings.get("iso", 0.5)),
                    float(settings.get("opacity", 1.0)),
                    fourth,
                ),
                # **The section planes.** This pass builds its own uniform
                # block, and it was built without them: `chunk_splat.wgsl`
                # tested `clipped()` faithfully against a plane count of zero,
                # so switching to splats silently un-cut the model -- measured
                # at 0.0% of pixels removed by a cut that takes 8% in the
                # sphere path, and 95.4% when moved.
                clip_plane=clip_plane,
            )
            self.__dict__["_splat_slots"] = 0
            keep += self._accumulate_gauss(
                encoder, gauss_field, gauss_objects, gauss_uniforms,
                container=splat_container, scene_anchor=anchor, mvp=mvp,
                view=view, proj_scale=point_scale,
                uniform_template=np.frombuffer(gauss_uniforms, dtype=np.float32),
                occluders=occluders, occluder_mvp=occluder_mvp, section=section,
            )
            # The data cloud's auto-contrast reference: the field's own
            # maximum, reduced on the GPU between the two passes that use it.
            if smlm_container:
                field_max_view, held = self._field_max(encoder, gauss_field)
                keep += held

        # -- Gaussian surface resolve pass ------------------------------------
        if gauss_field is not None:
            rp_gauss = encoder.begin_render_pass(
                color_attachments=[
                    {
                        "view": target_view if scene_colour_view is None else scene_colour_view,
                        "load_op": wgpu.LoadOp.load,
                        "store_op": wgpu.StoreOp.store,
                    }
                ],
                depth_stencil_attachment={
                    "view": depth_attachment_view,
                    "depth_load_op": wgpu.LoadOp.load,
                    "depth_store_op": wgpu.StoreOp.store,
                },
            )
            keep += self._resolve_gauss(rp_gauss, gauss_field, gauss_uniforms,
                                        smlm=bool(smlm_container),
                                        max_view=field_max_view)
            rp_gauss.end()
            if splat_container is not None and not smlm_container:
                capture_hiz()

        # -- the upscale: a reduced-scale scene stretched over the surface ----
        # Straight into the surface with a linear filter, no blending. It has
        # to happen before the outline and the chrome, which are drawn at full
        # size on top of it -- resampling text is what makes dynamic
        # resolution look broken rather than merely softer.
        # PRD-128 WP5: the quality lighting path -- map shadows, contact
        # shadows, SSAO -- multiplied over the opaque frame before the resolve,
        # so temporal accumulation smooths its PCF and kernel. The performance
        # preset (baked shadow and occlusion) never gets here.
        use_map, contact, ao_samples = postlight.wants(
            getattr(self, "shadows_mode", "baked"), getattr(self, "ao_mode", "baked"))
        if use_map or contact or ao_samples:
            slot_index = self._post_lighting(
                encoder, expanded, scene, state, view, proj, target_rel, light,
                target_view if scene_colour_view is None else scene_colour_view,
                depth_tex, (vx, vy, vw, vh), float(target_radius or scene.radius or 1.0),
                use_map, contact, ao_samples, slot_index, background, two_sided,
                section, container, depth_cue, point_scale, clip_plane=clip_plane)

        if taa is not None:
            # PRD-128 WP6: the resolve is also the upscale.
            taa.resolve(encoder, target_view, scene_colour_view, depth_tex.create_view(),
                        vp=unjittered_vp, viewport=out_viewport,
                        size=(self.width, self.height), src_size=(rw, rh),
                        reversed_z=CHIMOL_REVERSED_Z,
                        tex_size=(self.width, self.height))
        elif scene_colour_view is not None:
            # A reduced scale with anti-aliasing off: the plain bilinear
            # upscale of the drawn sub-rectangle (`temporal.wgsl` fs_upscale).
            self._post_passes().upscale(
                encoder, target_view, scene_colour_view,
                size=(self.width, self.height), src_size=(rw, rh))

        if self.__dict__.get("_overlay_layer_only"):
            # PRD-128 WP10: only the figure overlays and labels, over a clear
            # transparent target (the scene's depth stays, for the labels'
            # occlusion) -- what `ray` composites over its traced image.
            clear = encoder.begin_render_pass(color_attachments=[{
                "view": target_view, "clear_value": (0.0, 0.0, 0.0, 0.0),
                "load_op": wgpu.LoadOp.clear, "store_op": wgpu.StoreOp.store}])
            clear.end()
            silhouette = {"enabled": False}
            self.__dict__["_halo_draw"] = None
        self._finish_frame(encoder, target_view, state, silhouette, overlay, chrome,
                           depth_tex, (rw, rh), keep, timer)

    def _finish_frame(self, encoder, target_view, state, silhouette, overlay, chrome,
                      depth_tex, size, keep, timer) -> None:
        """The outline, the overlay and the chrome over the frame; then submit.

        Shared by a drawn frame and by a converged temporal frame, which
        presents its history and draws only this.
        """
        wgpu = self._wgpu
        rw, rh = size
        # -- second pass: the silhouette, then the chrome ---------------------
        # Separate, because the outline samples the depth buffer the first pass
        # wrote and a depth attachment cannot be sampled while attached. The
        # chrome rides along rather than taking a third pass, and it goes last:
        # an outline drawn over the object panel would trace the panel.
        outline = self._silhouette_params(state, silhouette)
        has_chrome = chrome is not None and len(chrome) > 0
        halo_draw = self.__dict__.get("_halo_draw")
        stereo_draw = self.__dict__.get("_stereo_draw")
        progressive_draw = self.__dict__.get("_progressive_draw")
        figure_draw = self.__dict__.get("_figure_draw")
        figure_vertices = labels_flat = None
        labels_deep = None
        if figure_draw is not None:
            figure_vertices, label_vertices, label_depths, occlude = figure_draw
            # Occlusion needs the scene's depth at output resolution: a frame
            # drawn at a reduced scale (a drag under dynamic resolution) draws
            # its labels on top for that frame.
            if label_vertices is not None:
                if occlude and (rw, rh) == (self.width, self.height):
                    labels_deep = (label_vertices, label_depths)
                else:
                    labels_flat = label_vertices
        if (
            outline is not None
            or stereo_draw is not None
            or progressive_draw is not None
            or halo_draw is not None
            or (overlay is not None and overlay.size)
            or has_chrome
            or figure_vertices is not None
            or labels_flat is not None
            or labels_deep is not None
        ):
            rp2 = encoder.begin_render_pass(
                color_attachments=[
                    {
                        "view": target_view,
                        "load_op": wgpu.LoadOp.load,
                        "store_op": wgpu.StoreOp.store,
                    }
                ],
            )
            if stereo_draw is not None:
                # PRD-128 WP14: the two eyes, laid into the scene column.
                live, mode, views, viewport = stereo_draw
                keep += live.composite(rp2, mode, views, viewport)
            if progressive_draw is not None:
                # PRD-128 round 5: the progressive trace's mean, from the GPU,
                # over the scene column; the overlays and the chrome go on top.
                accumulator, column = progressive_draw
                keep += accumulator.draw(rp2, column, self.format)
            if outline is not None:
                keep += self._draw_silhouette(rp2, depth_tex, outline, (rw, rh))
            if halo_draw is not None:
                keep += self.__dict__["_halo_state"].draw_halo(rp2, (rw, rh), *halo_draw)
            if overlay is not None and overlay.size:
                keep += self._draw_overlay(rp2, overlay)
            # PRD-128 WP10: the figure overlays and the 3-D labels -- scene
            # overlays, under the chrome, in every exported image.
            if figure_vertices is not None:
                keep += self._draw_ui(rp2, figure_vertices, slot="figure")
            if labels_flat is not None:
                keep += self._draw_ui(rp2, labels_flat, slot="labels")
            if labels_deep is not None:
                if "_ui_groups" not in self.__dict__:
                    # The label pass borrows the chrome's bind groups: one
                    # fully transparent triangle builds them.
                    empty = self.__dict__.setdefault(
                        "_ui_empty", np.zeros((3, UI_FLOATS_PER_VERTEX), np.float32))
                    keep += self._draw_ui(rp2, empty, slot="empty")
                rp2.end()
                keep += self._draw_labels3d(encoder, target_view, depth_tex, *labels_deep)
                rp2 = encoder.begin_render_pass(color_attachments=[{
                    "view": target_view, "load_op": wgpu.LoadOp.load,
                    "store_op": wgpu.StoreOp.store}])
            if has_chrome:
                keep += self._draw_ui(rp2, chrome)
            rp2.end()

        if timer is not None:
            timer.end(encoder)
        self._flush_uniforms()
        self.device.queue.submit([encoder.finish()])
        if self._field_pending is not None:
            self._field_contents, self._field_pending = self._field_pending, None
        if timer is not None:
            timer.submitted()
        if self.__dict__.pop("_hiz_submitted", False):
            self._hiz_arm()

    def _temporal_for_frame(self):
        """The :class:`~chimol.render.temporal.TemporalAA` for this frame, or ``None``.

        ``self.antialias`` (``off``/``fxaa``/``taa``, set by a host from the
        ``render_mode`` preset) decides. ``off`` releases the history, so the
        effect costs nothing when it is not selected.
        """
        mode = str(getattr(self, "antialias", "off") or "off")
        state = self.__dict__.get("_temporal")
        if mode == "off":
            if state is not None:
                state.configure("off", 1)
            return None
        fresh = state is None
        if fresh:
            state = temporal.TemporalAA(
                self.device, self.format, lambda name: (WGSL_DIR / name).read_text(encoding="utf-8"))
            self.__dict__["_temporal"] = state
        sharpen_before = state.sharpen
        # PRD-129 G4: the preset's sharpening strength (0 = no pass).
        state.configure(mode, int(getattr(self, "accumulate_samples", 16) or 16),
                        getattr(self, "sharpen", 0.0) or 0.0)
        state.timer = self.__dict__.get("gpu_timer")
        if fresh or (state.sharpen > 0.0 and sharpen_before <= 0.0):
            # Compile now, not on the first moving frame (PRD-129 G2).
            state.warm()
        return state

    def capabilities(self) -> dict:
        """What this renderer does with the frame, for ``doctor``.

        ``conservative_depth`` is the WGSL ``fragment_depth`` language feature
        (``@builtin(frag_depth, greater)``), which would let an impostor that
        writes its own depth keep early depth rejection. It is feature-detected
        and not used: no backend this engine runs on exposes it today
        (wgpu-native rejects the syntax; Chrome has it disabled), so the
        impostors keep exact per-pixel depth and the fragment savings come
        from the tight quad instead.
        """
        from emtk.gpu import api as wgpu  # noqa: PLC0415

        try:
            features = set(getattr(wgpu.gpu, "wgsl_language_features", ()) or ())
        except Exception:  # noqa: BLE001 - a binding that cannot say has none
            features = set()
        try:
            timestamps = "timestamp-query" in set(self.device.features)
        except Exception:  # noqa: BLE001
            timestamps = False
        return {
            "impostor_bounds": "exact projected rectangle",
            "cylinder_bounds": "oriented projected rectangle",
            "conservative_depth": "available, unused" if "fragment_depth" in features
            else "unavailable",
            "antialias": str(getattr(self, "antialias", "off") or "off"),
            "gpu_cull": bool(gpu_cull.ENABLED),
            "visibility_buffer": bool(visbuffer.ENABLED),
            "timestamps": timestamps,
        }

    #: Pipeline kinds that cast shadows in the shadow map.
    SHADOW_CASTERS = ("impostor", "impostor_instanced", "mesh", "mesh_instanced", "cylinder")

    def _post_lighting(self, encoder, expanded, scene, state, view, proj, target_rel, light,
                       colour_view, depth_tex, viewport, radius, use_map, contact,
                       ao_samples, slot_index, background, two_sided, section, container,
                       depth_cue, point_scale, clip_plane=None) -> int:
        """Draw (or reuse) the key-light shadow map, then the post pass."""
        from .export import max_texture_side  # noqa: PLC0415

        post = self.__dict__.get("_postlight")
        if post is None:
            post = self.__dict__["_postlight"] = postlight.PostLighting(self)
        centre_view = (view @ np.array([*target_rel, 1.0]))[:3]
        frame = int(self.__dict__.get("_post_frame", 0)) + 1
        self.__dict__["_post_frame"] = frame
        size = 1
        if use_map:
            size = min(postlight.shadow_size(getattr(self, "shadow_quality", "normal")),
                       max_texture_side(self.device))
            light_view, light_proj = postlight.light_frame(light.light_dir, centre_view, radius)
            post.light_clip = light_proj @ light_view
            key = (self._temporal_fingerprint(scene, background, light, section, container,
                                              False, two_sided, depth_cue),
                   tuple(np.round(np.asarray(view[:3, :3]), 6).ravel()),
                   tuple(np.round(centre_view, 6)), size, round(radius, 6))
            if post.needs_map(key):
                slot_index = self._draw_shadow_map(
                    encoder, post, size, expanded, view, light_view, light_proj,
                    light, slot_index, point_scale, clip_plane=clip_plane)
                post.mark_map(key)
        texel = 2.1 * radius / max(size, 1)
        bias = max(2.0 * texel, 0.002 * radius) / (2.5 * radius)
        post.post(encoder, colour_view, depth_tex, proj=proj, viewport=viewport,
                  light_dir=np.asarray(light.light_dir, dtype=np.float64), radius=radius,
                  use_map=use_map, contact=contact, ao_samples=ao_samples,
                  shadow_strength=float(np.clip(0.6 * float(light.key), 0.0, 0.75)),
                  frame_index=frame, reversed_z=CHIMOL_REVERSED_Z, bias=bias,
                  still_key=(self._temporal_fingerprint(scene, background, light, section,
                                                        container, False, two_sided, depth_cue),
                             repr(state), (self.width, self.height)))
        self.stats.count("post_lighting", 1)
        return slot_index

    @staticmethod
    def _planes_through(planes, transform):
        """View-space planes ``(n, d)`` re-expressed after the rigid ``transform``.

        ``x' = R x + t`` keeps ``n . x + d >= 0`` as ``(R n) . x' + d - (R n) . t``.
        """
        if not planes:
            return planes
        rot = np.asarray(transform, dtype=np.float64)[:3, :3]
        shift = np.asarray(transform, dtype=np.float64)[:3, 3]
        out = []
        for plane in planes:
            normal = rot @ np.asarray(plane[:3], dtype=np.float64)
            out.append([*normal, float(plane[3]) - float(normal @ shift)])
        return out

    def _draw_shadow_map(self, encoder, post, size, expanded, view, light_view, light_proj,
                         light, slot_index, point_scale, clip_plane=None) -> int:
        """The opaque scene's depth, seen from the key light, into ``post``'s map.

        Section planes cut the casters too: each
        object's view-space planes, carried into the light's frame, so what a
        plane cut away casts no shadow on what it left (and its caps cast).
        """
        wgpu = self._wgpu
        rp = encoder.begin_render_pass(
            color_attachments=[],
            depth_stencil_attachment={
                "view": post.map_view(size),
                "depth_clear_value": 0.0 if CHIMOL_REVERSED_Z else 1.0,
                "depth_load_op": wgpu.LoadOp.clear,
                "depth_store_op": wgpu.StoreOp.store,
            },
        )
        rp.set_viewport(0.0, 0.0, float(size), float(size), 0.0, 1.0)
        seen = set()
        for obj, kind, mode, copy_m in expanded:
            if mode != "opaque" or kind not in self.SHADOW_CASTERS:
                continue
            key = (id(obj), None if copy_m is None else id(copy_m))
            if key in seen:
                continue
            seen.add(key)
            geom = obj.geometry
            view_o = light_view @ (view if copy_m is None else view @ copy_m)
            normal_o = view_o.copy()
            normal_o[:3, 3] = 0.0
            mesh_encode = None
            if kind in ("mesh", "mesh_instanced"):
                self._vertex_buffer(geom, kind)
                mesh_encode = self._mesh_encode.get(self._geometry_signature(geom, kind))
            elif kind == "impostor_instanced":
                mesh_encode = (np.array([float(geom.positions.shape[0]), 0.0, 0.0]), 0.0)
            planes = self._planes_through(self._clip_for(obj, clip_plane), light_view)
            _ubo, bind = self._uniform_slot(slot_index, self._uniforms(
                light_proj @ view_o, view_o, light_proj, normal_o, 1e9, 0.0,
                (0.0, 0.0, 0.0), True, 1.0, point_scale,
                bool(geom.meta.get("world_radius", False)), light,
                mesh_encode=mesh_encode, clip_plane=planes or None))
            slot_index += 1
            rp.set_pipeline(post.shadow_pipeline(kind))
            rp.set_bind_group(0, bind[0], [bind[1]])
            rule = PIPELINES.get(kind).draw
            if PIPELINES.get(kind).attributes:
                rp.set_vertex_buffer(0, self._vertex_buffer(geom, kind))
            else:
                rp.set_vertex_buffer(0, self._dummy_buffer())
            if kind == "impostor_instanced":
                rp.set_bind_group(1, self._instance_points_group(geom))
                rp.draw(6, int(getattr(geom, "instance_count", 1) * geom.vertex_count), 0, 0)
            elif rule.mode == "instanced":
                rp.draw(rule.vertices_per_instance, rule.instance_count(geom), 0, 0)
            elif rule.mode == "instanced_indexed":
                rp.set_index_buffer(self._index_buffer(geom), wgpu.IndexFormat.uint32)
                rp.set_bind_group(1, self._instance_group(geom))
                rp.draw_indexed(int(geom.indices.size), rule.instance_count(geom), 0, 0, 0)
            elif geom.indices is not None:
                rp.set_index_buffer(self._index_buffer(geom), wgpu.IndexFormat.uint32)
                rp.draw_indexed(int(geom.indices.size), 1, 0, 0, 0)
            self.stats.count("shadow_draws", 1)
        rp.end()
        return slot_index

    def _visbuffer(self):
        """The visibility-buffer state, built on first use."""
        vb = self.__dict__.get("_vis")
        if vb is None:
            vb = self.__dict__["_vis"] = visbuffer.VisBuffer(self)
        return vb

    def _post_passes(self):
        """The upscale pass, which needs no temporal state (mode ``off``)."""
        post = self.__dict__.get("_post")
        if post is None:
            post = temporal.TemporalAA(
                self.device, self.format, lambda name: (WGSL_DIR / name).read_text(encoding="utf-8"))
            self.__dict__["_post"] = post
        return post

    def accumulating(self) -> bool:
        live = self.__dict__.get("_live_stereo")
        if live is not None and live.eyes and live.accumulating():
            return True
        return self._accumulating_mono()

    def _accumulating_mono(self) -> bool:
        """Whether a still frame drawn now would still sharpen the picture.

        A host asks after each frame and, while this says yes, requests the
        next one: on-demand drawing would otherwise stop at the first still
        frame, one sample into a sixteen-sample accumulation.
        """
        state = self.__dict__.get("_temporal")
        return bool(state is not None and state.accumulating())

    @staticmethod
    def _temporal_fingerprint(scene, background, light, section, container, volumes,
                              two_sided, depth_cue) -> tuple:
        """What the scene draws, for the temporal history's reset."""
        objects = tuple(
            (id(o.geometry), o.render_mode,
             None if o.material is None else float(o.material.opacity))
            for o in scene.objects)
        return (objects, tuple(float(c) for c in background), repr(light), repr(section),
                id(container) if container is not None else None, bool(volumes),
                bool(two_sided), repr(depth_cue))


_register_builtin_pipelines(
    WgpuMeshRenderer.interleave,
    WgpuMeshRenderer.interleave_impostors,
    WgpuMeshRenderer.interleave_cylinders,
    WgpuMeshRenderer.interleave_lines,
)
