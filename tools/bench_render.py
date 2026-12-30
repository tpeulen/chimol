"""Render benchmark that waits for the GPU.

Not shipped, not a test: it says what a frame costs so the rendering work
packages of PRD-128 can report before/after numbers against one baseline.

Every frame is timed **to GPU completion**. A benchmark that stops the clock
when Python returns from ``submit`` measures encoding, not rendering -- the
GPU may still be drawing -- which was the defect of the
older numbers. Here each frame either reads back its timestamp queries (GPU
time, when the adapter has ``timestamp-query``) or waits on
``on_submitted_work_done`` (wall time, always). Both are reported.

Scenes (loaded through the command layer, exactly as a user would)::

    1crn       ~330 atoms      (RCSB, cached; 148l from the demos as fallback)
    complex    186k atoms      (the SARS-CoV-2 virion, PetWorld demo cache)
    assembly   2.2M atoms      (that virion instanced 12x on a grid; an
                               orthographic camera -- slot 17 is +45, and in
                               PyMOL's convention a positive field of view is
                               orthoscopic)
    container  11M atoms       (the gigastream `.chm.pto` demo container)
    container_near             (the same, camera at 0.12x the framing distance)
    many       500 objects     (two residues of 148l, copied 500 times on a grid
                               with ``create``/``translate``; PRD-129 G2's
                               CPU-bound scene, drawn as sticks)
    complex_near               (the virion, camera at 0.12x: the membrane hides the rest)
    assembly_near              (the grid, camera at 0.3x, before the middle virion)
    ribo64     10.1M atoms     (RCSB 3J9M, 158k atoms, instanced 64x on an 8x8
                               grid: PRD-129 N1's far view)
    ribo64_near                (the same grid, camera at 0.3x)
    3j9m       158k atoms      (RCSB 3J9M alone: PRD-129 N3's meshes)
    3j9m_near                  (the same, camera at 0.3x)

Each structure scene is measured as ``spheres``, ``cartoon`` and ``surface``
(the assembly as spheres, the container only as itself), with the camera still and moving (a ``turn``
between frames), at 1920x1080 and 3840x2160.

    python tools/bench_render.py                     # everything
    python tools/bench_render.py --scenes 1crn complex --reps spheres --sizes 4k
    python tools/bench_render.py --json out.json     # machine-readable
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time
import urllib.request

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CACHE = pathlib.Path(os.environ.get("CHIMOL_BENCH_CACHE",
                                    pathlib.Path.home() / ".cache" / "chimol-bench"))
DEMO_CACHE = pathlib.Path.home() / ".chimol" / "chimol_demos"
DEMOS = ROOT / "chimol" / "data" / "demos"

SIZES = {"1080p": (1920, 1080), "4k": (3840, 2160)}
REPS = ("spheres", "cartoon", "surface")


def _rcsb(code: str) -> pathlib.Path | None:
    """A cached RCSB mmCIF, downloaded once; ``None`` offline."""
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{code.lower()}.cif.gz"
    plain = CACHE / f"{code.lower()}.cif"
    if plain.exists():
        return plain
    if not path.exists():
        url = f"https://files.rcsb.org/download/{code.upper()}.cif.gz"
        try:
            urllib.request.urlretrieve(url, path)
        except Exception as exc:  # noqa: BLE001 - offline is a skip, not a crash
            print(f"  ({code}: download failed: {exc})", file=sys.stderr)
            return None
    return path


def scene_source(name: str):
    """``(kind, path)`` for a scene name, or ``None`` when unavailable."""
    if name == "1crn":
        path = _rcsb("1crn") or (DEMOS / "148l.pdb")
        return "structure", path
    if name in ("ribosome", "ribosome_near"):
        # RCSB 6QZP, a ribosome (~200k atoms): the large sticks scene (WP18).
        path = _rcsb("6qzp")
        return ("structure", path) if path is not None else None
    if name in ("complex", "complex_near"):
        path = DEMO_CACHE / "sarscov2_1.cif.gz"
        return ("structure", path) if path.exists() else None
    if name in ("assembly", "assembly_near"):
        path = DEMO_CACHE / "sarscov2_1.cif.gz"
        return ("assembly", path) if path.exists() else None
    if name in ("3j9m", "3j9m_near"):
        # RCSB 3J9M, the mitoribosome (158k atoms): PRD-129 N3's surface and
        # cartoon (1.69M surface triangles).
        path = _rcsb("3j9m")
        return ("structure", path) if path is not None else None
    if name in ("ribo64", "ribo64_near"):
        path = _rcsb("3j9m")
        return ("assembly64", path) if path is not None else None
    if name in ("container", "container_near"):
        path = DEMO_CACHE / "postsynmushroom.chm.pto"
        return ("container", path) if path.exists() else None
    if name == "many":
        return "many", DEMOS / "148l.pdb"
    raise ValueError(name)


#: The ``many`` scene's object count (PRD-129 G2: "500 copies of a ligand").
MANY_COPIES = 500


def load_many(app, path, copies: int = MANY_COPIES) -> None:
    """``copies`` small objects on a 25-wide grid, made as a user would."""
    app.cmd.do(f"load {path}")
    app.cmd.do("create lig, 148l and resi 1-2")
    app.cmd.do("delete 148l")
    for i in range(1, copies):
        app.cmd.do(f"create lig{i}, lig")
        app.cmd.do(f"translate [{(i % 25) * 8},{(i // 25) * 8},0], lig{i}")


def make_device():
    """A device with timestamp queries when the adapter offers them."""
    from emtk.gpu import api as wgpu

    adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
    features = [f for f in ("timestamp-query",) if f in set(adapter.features)]
    device = adapter.request_device_sync(required_features=features)
    return device, dict(adapter.info)


def percentile(values, q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=float), q)) if values else float("nan")


def assembly_frame(app, copies: int = 12, cols: int = 4):
    """``(scene, args, state)``: the loaded spheres instanced ``copies`` times.

    The >=2M-atom scene. A 186k-atom virion drawn 12 times on a 4x3 grid
    (2.2M atoms) through the instanced impostor path -- the same seam a
    PetWorld assembly's placements take -- with a camera that frames the grid.
    """
    import dataclasses

    from chimol.render.pack import PackedScene

    args = app.renderer.frame_arguments()
    base = args.pop("scene")
    points = [o for o in base.objects if o.geometry.kind == "points"]
    obj = points[0]
    pos = obj.geometry.positions
    extent = float(np.ptp(pos, axis=0).max()) * 1.1
    rows = max(1, copies // cols)
    transforms = []
    for k in range(copies):
        m = np.eye(4, dtype=np.float32)
        m[0, 3] = (k % cols - (cols - 1) / 2.0) * extent
        m[1, 3] = (k // cols - (rows - 1) / 2.0) * extent
        transforms.append(m)
    geom = dataclasses.replace(obj.geometry, instance_transforms=np.stack(transforms))
    scene = PackedScene(objects=[dataclasses.replace(obj, geometry=geom)],
                        center=base.center, center_f64=base.center_f64,
                        radius=extent * cols * 0.6)
    centre = np.asarray(getattr(base, "center_f64", base.center), dtype=float)
    distance = extent * cols * 1.25
    state = [1, 0, 0, 0, 1, 0, 0, 0, 1, 0.0, 0.0, -distance,
             *centre, distance * 0.3, distance * 2.0, 45.0]
    args["target_radius"] = scene.radius
    for key in ("chrome", "overlay", "viewport", "view_state"):
        args.pop(key, None)
    return scene, args, state


def _turned(state, degrees: float):
    """``state`` with its rotation turned about the view's y axis."""
    a = np.radians(degrees)
    c, s = np.cos(a), np.sin(a)
    turn = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    rot = np.asarray(state[:9], dtype=float).reshape(3, 3) @ turn
    return [*rot.ravel().tolist(), *state[9:]]


def _closer(state, factor: float):
    """``state`` with the camera distance (slot 11) scaled by ``factor``."""
    out = list(state)
    out[11] = float(out[11]) * factor
    out[15] = float(out[15]) * factor   # the near plane comes along
    return out


#: Camera distance factors of the ``*_near`` views. The container's puts the
#: camera inside the spine's outer shell, measured before at 10-13 fps;
#: the virion's against its membrane; the assembly's just in front of the
#: middle virion of the grid.
NEAR_FACTORS = {"container_near": 0.12, "complex_near": 0.12, "assembly_near": 0.3,
                "ribo64_near": 0.3, "3j9m_near": 0.3,
                "ribosome_near": 0.35}
NEAR_FACTOR = NEAR_FACTORS["container_near"]


def time_frames(app, device, size, *, frames: int, warmup: int, moving: bool,
                fixed=None, near: float = 0.0) -> dict:
    """Render ``frames`` frames of the app's current scene at ``size``.

    ``fixed`` is a ``(scene, args, state)`` to draw instead of the app's own
    frame (the synthetic assembly); a moving camera then turns ``state``.

    Returns medians and 90th percentiles of the synced wall time and (when
    available) the GPU timestamp time, in milliseconds.
    """
    from emtk.gpu import api as wgpu

    from chimol.render.gpu_timer import GpuTimer
    from chimol.render.wgpu_backend import WgpuMeshRenderer

    width, height = size
    renderer = WgpuMeshRenderer(width, height, device=device)
    renderer.antialias = ANTIALIAS
    renderer.shadows_mode, renderer.ao_mode = SHADOWS, AO
    renderer.sharpen = SHARPEN
    renderer.render_scale = SCALE
    timer = GpuTimer(device)
    renderer.gpu_timer = timer
    canvas = app.renderer
    if getattr(canvas, "_volume", None):
        renderer.set_volumes(canvas._volume)
    target = device.create_texture(
        size=(width, height, 1), format=renderer.format,
        usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC,
    )
    view = target.create_view()
    if fixed is None:
        args = canvas.frame_arguments()
        scene = args.pop("scene")
    else:
        scene, args, base_state = fixed
        args = dict(args)
    # The scene alone: no chrome, no panel overlay, the whole target.
    for key in ("chrome", "overlay", "viewport", "view_state"):
        args.pop(key, None)
    wall, gpu, idle = [], [], []
    passes: dict[str, list] = {}
    ends: dict[str, list] = {}
    for i in range(warmup + frames):
        if fixed is not None:
            state = _turned(base_state, 2.0 * i) if moving else base_state
            if near:
                state = _closer(state, near)
        else:
            if moving:
                app.cmd.do("turn y, 2")
            state = canvas.get_view_state()
            if near:
                state = _closer(state, near)
        t0 = time.perf_counter()
        renderer.render_into(view, scene, state, **args)
        if timer._submitted_at is None:
            # A renderer without the WP0 hook (an older checkout, for a
            # before/after run): sync from here, with no pass stamps.
            timer.submitted()
        scene_ms, idle_ms = timer.read()
        elapsed = (time.perf_counter() - t0) * 1000.0
        if i >= warmup:
            wall.append(elapsed)
            idle.append(idle_ms)
            if scene_ms is not None:
                gpu.append(scene_ms)
            for name, ms in timer.passes_ms.items():
                passes.setdefault(name, []).append(ms)
            for name, ms in timer.ends_ms.items():
                ends.setdefault(name, []).append(ms)
    return {
        "wall_median": percentile(wall, 50), "wall_p90": percentile(wall, 90),
        "gpu_median": percentile(gpu, 50) if gpu else None,
        "gpu_p90": percentile(gpu, 90) if gpu else None,
        "idle_median": percentile(idle, 50), "idle_p90": percentile(idle, 90),
        "frames": frames,
        # Named passes stamped by the renderer (PRD-129: taa, sharpen, gtao,
        # postlight), median ms over the frames that ran them.
        "passes": {name: percentile(v, 50) for name, v in passes.items()},
        # Their end stamps after the scene pass's end (see gpu_timer: the
        # numbers to difference between A/B rows on a tile-based GPU).
        "ends": {name: percentile(v, 50) for name, v in ends.items()},
    }


def make_app(settings_dir: pathlib.Path):
    os.environ.setdefault("CHIMOL_SETTINGS_DIR", str(settings_dir))
    from chimol.hosts.native.app import ChimolApp

    app = ChimolApp(size=(1280, 720), backend="offscreen")
    app.renderer._internal_gui._persist_enabled = False
    return app


#: ``--antialias``: what the benchmark's renderer draws with (default off, so
#: rows stay comparable with the WP0 baseline; a still TAA row is the
#: converged, present-only frame once the warm-up has accumulated).
ANTIALIAS = "off"
#: ``--shadows`` / ``--ao``: the WP5 effect settings (default: the baked path,
#: i.e. no post pass -- what every earlier row measured).
SHADOWS, AO = "baked", "baked"
#: ``--container-detail``: pin the container's ``detail_px`` (None: it steers).
CONTAINER_DETAIL = None
#: ``--sharpen`` / ``--scale``: PRD-129 G4's strength and a fixed render scale.
SHARPEN, SCALE = 0.0, 1.0


def run(scenes, reps, sizes, cameras, frames, warmup, out=None) -> list[dict]:
    import tempfile

    device, info = make_device()
    app = make_app(pathlib.Path(tempfile.mkdtemp(prefix="chimol-bench-")))
    print(f"# adapter: {info.get('device', '?')} ({info.get('backend_type', '?')}), "
          f"timestamps: {'timestamp-query' in set(device.features)}")
    print(f"{'scene':10s} {'rep':8s} {'size':6s} {'camera':7s} "
          f"{'wall med':>9s} {'wall p90':>9s} {'pass med':>9s} {'pass p90':>9s} {'idle med':>9s}")
    rows = []
    for name in scenes:
        source = scene_source(name)
        if source is None:
            print(f"{name:10s} (unavailable, skipped)")
            continue
        kind, path = source
        app.cmd.do("delete all")
        t0 = time.perf_counter()
        if kind == "container":
            app.cmd.do(f"stream {path}")
            scene_reps = ["container"]
            if CONTAINER_DETAIL is not None:
                # Pinned: the frame-time controller off, so A/B rows draw the
                # same cut; default: the container steers, as shipped.
                streamed = app.renderer.frame_arguments().get("container")
                streamed.adaptive = False
                streamed.detail_px = float(CONTAINER_DETAIL)
        elif kind in ("assembly", "assembly64"):
            app.cmd.do(f"load {path}")
            scene_reps = ["spheres"]
        elif kind == "many":
            load_many(app, path)
            scene_reps = ["sticks"]
        else:
            app.cmd.do(f"load {path}")
            scene_reps = list(reps)
        load_s = time.perf_counter() - t0
        for rep in scene_reps:
            t0 = time.perf_counter()
            if rep != "container":
                app.cmd.do(f"as {rep}")
            app.cmd.do("orient")
            app.cmd.do("zoom all")
            app.renderer.frame_arguments()  # build the representation now
            build_s = time.perf_counter() - t0
            fixed = (assembly_frame(app) if kind == "assembly" else
                     assembly_frame(app, 64, 8) if kind == "assembly64" else None)
            for size_name in sizes:
                for camera in cameras:
                    row = time_frames(app, device, SIZES[size_name], frames=frames,
                                      warmup=warmup, moving=camera == "moving",
                                      near=NEAR_FACTORS.get(name, 0.0),
                                      fixed=fixed)
                    row.update(scene=name, rep=rep, size=size_name, camera=camera,
                               load_s=load_s, build_s=build_s)
                    rows.append(row)
                    gm = "-" if row["gpu_median"] is None else f"{row['gpu_median']:9.2f}"
                    gp = "-" if row["gpu_p90"] is None else f"{row['gpu_p90']:9.2f}"
                    print(f"{name:10s} {rep:8s} {size_name:6s} {camera:7s} "
                          f"{row['wall_median']:9.2f} {row['wall_p90']:9.2f} {gm:>9s} {gp:>9s} "
                          f"{row['idle_median']:9.2f}",
                          flush=True)
                    if row["ends"]:
                        print("    pass ends after the scene pass: " + ", ".join(
                            f"{k} {v:.3f}" for k, v in sorted(row["ends"].items(),
                                                             key=lambda kv: kv[1])), flush=True)
    if out:
        pathlib.Path(out).write_text(json.dumps({"adapter": info, "rows": rows}, indent=1))
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scenes", nargs="+", default=["1crn", "complex", "assembly", "container", "container_near"])
    parser.add_argument("--reps", nargs="+", default=list(REPS))
    parser.add_argument("--sizes", nargs="+", default=list(SIZES), choices=list(SIZES))
    parser.add_argument("--cameras", nargs="+", default=["still", "moving"],
                        choices=["still", "moving"])
    parser.add_argument("--frames", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--json", dest="out")
    parser.add_argument("--antialias", default="off", choices=["off", "fxaa", "taa"])
    parser.add_argument("--shadows", default="baked",
                        choices=["baked", "map", "map+contact", "off"])
    parser.add_argument("--ao", default="baked",
                        choices=["baked", "baked+gtao_low", "baked+gtao_high"])
    parser.add_argument("--sharpen", type=float, default=0.0,
                        help="the TAA sharpen strength (PRD-129 G4; needs --antialias taa)")
    parser.add_argument("--scale", type=float, default=1.0,
                        help="a fixed render scale (dynamic resolution's lever)")
    parser.add_argument("--container-detail", type=float, default=None,
                        help="pin the container's detail_px (default: frame-time steered)")
    a = parser.parse_args(argv)
    global ANTIALIAS, SHADOWS, AO, CONTAINER_DETAIL, SHARPEN, SCALE
    SHARPEN, SCALE = a.sharpen, a.scale
    CONTAINER_DETAIL = a.container_detail
    ANTIALIAS = a.antialias
    SHADOWS, AO = a.shadows, a.ao
    run(a.scenes, a.reps, a.sizes, a.cameras, a.frames, a.warmup, a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
