"""Benchmark the `.chm.pto` container on the largest PetWorld model there is.

Not shipped, and not a test: a test says whether the picture is right, and this
says what it costs. It answers the three questions the container exists for, at
a size where they can only be answered by measuring:

1. **Does opening stay flat?** The index is the only eager read, so opening a
   345M-atom container should cost what opening a 3.45M-atom one costs.
2. **Does a frame cost what is on screen?** The traversal culls and stops at the
   coarsest level that still looks right, so frame time should track the
   *visible* atoms, not the file's.
3. **Does the residency path hold?** Bytes go mapping -> GPU with no repacking,
   under a VRAM budget, while the camera moves.

The source is `postsynmushroom_2.cif.gz` -- 3.45M unique atoms, the largest
PetWorld structure in the tree. To go past it the prototype is **placed on a
lattice**: `--copies 100` writes a container of 345M atoms without ever holding
more than the prototype and one chunk, which is also exactly how the model is
built in the first place (a prototype and a list of placements).

    python tools/chm_benchmark.py --copies 1 8 27
    python tools/chm_benchmark.py --copies 100 --out /path/with/room --keep
"""
from __future__ import annotations

import argparse
import pathlib
import shutil
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from chimol.io.structure import _parse_mmcif_fast  # noqa: E402
from chimol.render import pack, scene  # noqa: E402
from chimol.render.chm import ContainerView, build_chm  # noqa: E402
from chimol.render.wgpu_backend import WgpuMeshRenderer  # noqa: E402

SOURCE = ROOT / "chimol" / "data" / "demos" / "postsynmushroom_2.cif.gz"
#: CPK-ish, vectorised: the per-atom Python loop in ``core.colors`` is a minute
#: at this size and colour is not what is being measured.
ELEMENT_RGB = {
    "C": (0.50, 0.55, 0.55), "N": (0.19, 0.31, 0.97), "O": (1.00, 0.05, 0.05),
    "S": (0.90, 0.78, 0.20), "P": (1.00, 0.50, 0.00), "H": (0.90, 0.90, 0.90),
}
DEFAULT_RGB = (0.80, 0.80, 0.80)


def element_colours(elements: np.ndarray) -> np.ndarray:
    """(n, 4) float32 RGBA by element, without a per-atom loop."""
    rgba = np.zeros((elements.shape[0], 4), dtype=np.float32)
    rgba[:, :3] = DEFAULT_RGB
    rgba[:, 3] = 1.0
    values, inverse = np.unique(elements, return_inverse=True)
    for i, raw in enumerate(values):
        symbol = (raw.decode() if isinstance(raw, bytes) else str(raw)).strip().upper()
        rgba[inverse == i, :3] = ELEMENT_RGB.get(symbol, DEFAULT_RGB)
    return rgba


def lattice(count: int, step: float) -> np.ndarray:
    """``count`` placements on the tightest cube lattice that holds them."""
    side = int(np.ceil(count ** (1 / 3)))
    grid = [(x, y, z) for x in range(side) for y in range(side) for z in range(side)]
    return np.array(grid[:count], dtype=np.float64) * step


def human(n: float, unit: str = "B") -> str:
    for scale, suffix in ((1e9, "G"), (1e6, "M"), (1e3, "k")):
        if abs(n) >= scale:
            return f"{n / scale:.2f} {suffix}{unit}"
    return f"{n:.0f} {unit}"


def build(prototype, copies: int, out: pathlib.Path, levels: int) -> tuple[pathlib.Path, float]:
    xyz, radii, rgba, span = prototype
    placements = None if copies == 1 else lattice(copies, span * 1.05)
    t0 = time.perf_counter()
    path = build_chm(xyz, radii, rgba, None, out / f"mushroom_x{copies}",
                     levels=levels, copies=placements, source=SOURCE.name)
    return path, time.perf_counter() - t0


def flythrough(view: ContainerView, renderer: WgpuMeshRenderer, steps: int) -> list[dict]:
    """Fly from outside the whole model down to atom scale, measuring each stop."""
    empty = pack.pack_scene(scene.Scene(objects=[], center=tuple(view.center),
                                        radius=view.radius))
    rows = []
    # One warm-up frame: the first draw of a session compiles the shader and
    # builds the pipeline, which is half a second that belongs to neither the
    # container nor the camera.
    warm = [1, 0, 0, 0, 1, 0, 0, 0, 1, 0.0, 0.0, -float(view.radius * 3.0),
            *view.center, 0.1, float(view.radius * 20.0), 45.0]
    renderer.render(empty, warm, container=view)
    renderer.__dict__.pop("_chunk_vbo_cache", None)
    renderer.__dict__.pop("chunk_stats", None)

    far = view.radius * 3.0
    near = max(view.radius * 0.004, 12.0)
    for i in range(steps):
        t = i / max(steps - 1, 1)
        distance = far * (near / far) ** t
        # Walk the target as well as the distance: a fly-through that only
        # zooms re-reads the same chunks and flatters the residency cache.
        offset = view.radius * 0.35 * np.array([np.sin(t * 6.0), np.cos(t * 4.0), t - 0.5])
        target = view.center + offset
        state = [1, 0, 0, 0, 1, 0, 0, 0, 1, 0.0, 0.0, -float(distance),
                 *target, 0.1, float(view.radius * 20.0), 45.0]
        t0 = time.perf_counter()
        chosen = view.select(*_camera(renderer, state, view))
        t_select = time.perf_counter() - t0
        t1 = time.perf_counter()
        image = renderer.render(empty, state, container=view)
        t_frame = time.perf_counter() - t1
        rows.append({
            "distance": distance, "select_ms": t_select * 1e3, "frame_ms": t_frame * 1e3,
            "chunks": int(chosen.size), "atoms": view.stats["atoms"],
            "bytes": view.stats["bytes"], "visited": view.stats["visited"],
            "culled": view.stats["culled"], "levels": dict(view.stats["levels"]),
            "lit": int((image.sum(axis=2) > 10).sum()),
        })
    return rows


def _camera(renderer: WgpuMeshRenderer, state, view: ContainerView):
    """The (mvp, view, proj_scale) the renderer will use for this state."""
    from chimol.core.camera.view_state import unpack_view_state
    from chimol.render.wgpu_backend import perspective, view_matrix

    s = unpack_view_state(state)
    anchor = np.asarray(view.center, dtype=np.float64)
    v = view_matrix(s.rotation, np.asarray(s.target, np.float64) - anchor, s.distance, s.shift)
    p = perspective(s.fov, renderer.width / renderer.height, max(s.near, 1e-3), s.far)
    return p @ v, v, renderer.point_scale(s.fov), anchor


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--copies", type=int, nargs="+", default=[1, 8],
                        help="how many placements of the prototype per container")
    parser.add_argument("--out", type=pathlib.Path, default=None)
    parser.add_argument("--steps", type=int, default=9)
    parser.add_argument("--levels", type=int, default=9)
    parser.add_argument("--size", type=int, nargs=2, default=(1280, 720))
    parser.add_argument("--keep", action="store_true", help="leave the containers on disk")
    args = parser.parse_args()

    if not SOURCE.is_file():
        print(f"missing {SOURCE}", file=sys.stderr)
        return 2
    out = args.out or pathlib.Path("/tmp") / "chm-benchmark"
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    payload = _parse_mmcif_fast(str(SOURCE))
    t_parse = time.perf_counter() - t0
    xyz = np.asarray(payload.coords, dtype=np.float64)
    radii = np.asarray(payload.atom_radii, dtype=np.float64)
    elements = payload.atoms["element"] if payload.atoms is not None else np.array([b"C"])
    rgba = element_colours(np.asarray(elements))
    span = float((xyz.max(axis=0) - xyz.min(axis=0)).max())
    print(f"source   {SOURCE.name}: {xyz.shape[0]:,} atoms, span {span:.0f} A, "
          f"parsed in {t_parse:.2f}s (snapshot v3)")

    renderer = WgpuMeshRenderer(width=args.size[0], height=args.size[1])
    for copies in args.copies:
        path, t_build = build((xyz, radii, rgba, span), copies, out, args.levels)
        size = path.stat().st_size
        t0 = time.perf_counter()
        view = ContainerView.open(path, budget_bytes=1 << 30)
        t_open = time.perf_counter() - t0
        meta = view.index.meta
        print(f"\n=== x{copies}: {meta['n_atoms']:,} atoms "
              f"({human(size)} on disk, {size / meta['n_atoms']:.1f} B/atom) ===")
        print(f"  build {t_build:7.1f} s   open {t_open * 1e3:7.2f} ms   "
              f"chunks {meta['n_chunks']:,} over {meta['levels']} levels   "
              f"index {view.index.table.nbytes / 1e6:.1f} MB")
        print(f"  {'distance':>10} {'chunks':>7} {'atoms drawn':>13} {'bytes':>10} "
              f"{'select':>8} {'frame':>9} {'lit px':>8}  levels")
        rows = flythrough(view, renderer, args.steps)
        for row in rows:
            print(f"  {row['distance']:10.0f} {row['chunks']:7d} {row['atoms']:13,} "
                  f"{human(row['bytes']):>10} {row['select_ms']:7.2f}ms "
                  f"{row['frame_ms']:8.1f}ms {row['lit']:8,}  {row['levels']}")
        frames = np.array([r["frame_ms"] for r in rows])
        print(f"  frame: median {np.median(frames):.1f} ms, worst {frames.max():.1f} ms; "
              f"GPU chunk cache {getattr(renderer, 'chunk_stats', {})}")
        view.close()
        if not args.keep:
            path.unlink(missing_ok=True)
    if not args.keep:
        shutil.rmtree(out, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
