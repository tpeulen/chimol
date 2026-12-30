"""Gigastructure LOD fidelity: the PRD-130 metric (not shipped, not a test).

A streamed container's picture at a given ``detail_px`` against the
full-detail reference -- the same view at ``detail_px`` 0.75 (in output
pixels), rendered at 2x supersample and box-filtered down -- scored three ways:

* **luma MAE** and **chroma MAE** (0..255) after a 1.5 px Gaussian blur of
  both images, so sub-pixel noise does not count and shape and colour do;
* the **lattice detector**: the peak-to-median ratio of the 2-D magnitude
  spectrum of the (unblurred) luma residual, over the band of periods a blob
  lattice can have (3..48 px). A regular lattice of stand-ins puts its energy
  in a few spikes; noise and edges spread it.

Views (the camera is ``orient; zoom all`` and the distance scaled):

    mushroom_far   postsynmushroom.chm.pto, distance x 1.0
    mushroom_mid   the same, x 0.4
    mushroom_near  the same, x 0.12 (bench_render's ``container_near``)
    stubby_far     postsynstubby.chm.pto, x 1.0
    presyn_far     presynapse.chm.pto, x 1.0

    python tools/lod_fidelity.py                         # every view, detail 12 and 1.5
    python tools/lod_fidelity.py --views mushroom_far --details 12 6 3 1.5
    python tools/lod_fidelity.py --save pictures --tag before
    python tools/lod_fidelity.py --json out.json

Containers are read from the demo cache (``CHIMOL_DEMO_CACHE`` or
``~/.chimol/chimol_demos``); a missing one is skipped.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import tempfile
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DEMO_CACHE = pathlib.Path(os.environ.get(
    "CHIMOL_DEMO_CACHE", pathlib.Path.home() / ".chimol" / "chimol_demos"))

VIEWS = {
    "mushroom_far": ("postsynmushroom.chm.pto", 1.0),
    "mushroom_mid": ("postsynmushroom.chm.pto", 0.4),
    "mushroom_near": ("postsynmushroom.chm.pto", 0.12),
    "stubby_far": ("postsynstubby.chm.pto", 1.0),
    "presyn_far": ("presynapse.chm.pto", 1.0),
}

#: The PRD's image size.
SIZE = (1200, 800)
#: The reference: this detail (output pixels) at this supersample.
REFERENCE_DETAIL = 0.75
REFERENCE_SS = 2
#: The blur the error is taken after, in output pixels.
BLUR_SIGMA = 1.5
#: Lattice periods considered, in pixels.
LATTICE_PERIODS = (3.0, 48.0)


# ---- the metric (pure numpy) -------------------------------------------------

def _luma_chroma(img: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rec.709 Y, Cb, Cr of an ``(h, w, 3)`` uint8/float image, in 0..255."""
    rgb = np.asarray(img, dtype=np.float64)[..., :3]
    y = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    cb = (rgb[..., 2] - y) / 1.8556
    cr = (rgb[..., 0] - y) / 1.5748
    return y, cb, cr


def _gauss_kernel(sigma: float) -> np.ndarray:
    radius = max(int(np.ceil(3.0 * sigma)), 1)
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def blur(channel: np.ndarray, sigma: float = BLUR_SIGMA) -> np.ndarray:
    """Separable Gaussian blur with edge clamping."""
    k = _gauss_kernel(sigma)
    r = k.shape[0] // 2
    out = np.asarray(channel, dtype=np.float64)
    for axis in (0, 1):
        pad = [(0, 0), (0, 0)]
        pad[axis] = (r, r)
        p = np.pad(out, pad, mode="edge")
        acc = np.zeros_like(out)
        for i, w in enumerate(k):
            sl = [slice(None), slice(None)]
            sl[axis] = slice(i, i + out.shape[axis])
            acc += w * p[tuple(sl)]
        out = acc
    return out


def lattice_score(residual: np.ndarray, periods=LATTICE_PERIODS) -> float:
    """Peak-to-median of the residual's magnitude spectrum in the lattice band."""
    r = np.asarray(residual, dtype=np.float64)
    r = r - r.mean()
    h, w = r.shape
    window = np.outer(np.hanning(h), np.hanning(w))
    spec = np.abs(np.fft.rfft2(r * window))
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.rfftfreq(w)[None, :]
    f = np.sqrt(fx * fx + fy * fy)
    band = (f >= 1.0 / periods[1]) & (f <= 1.0 / periods[0])
    values = spec[band]
    median = float(np.median(values))
    if median <= 0.0:
        return 0.0
    return float(values.max() / median)


def score(img: np.ndarray, ref: np.ndarray) -> dict:
    """The PRD-130 numbers for ``img`` against ``ref`` (same shape)."""
    yi, bi, ri = _luma_chroma(img)
    yr, br, rr = _luma_chroma(ref)
    luma = float(np.mean(np.abs(blur(yi) - blur(yr))))
    chroma = float(np.mean(np.hypot(blur(bi) - blur(br), blur(ri) - blur(rr))))
    return {"luma": luma, "chroma": chroma, "lattice": lattice_score(yi - yr)}


def downsample(img: np.ndarray, factor: int) -> np.ndarray:
    """Box filter by an integer ``factor``."""
    if factor == 1:
        return np.asarray(img)
    h, w = img.shape[0] // factor, img.shape[1] // factor
    a = np.asarray(img[:h * factor, :w * factor, :3], dtype=np.float64)
    a = a.reshape(h, factor, w, factor, 3).mean(axis=(1, 3))
    return np.clip(np.rint(a), 0, 255).astype(np.uint8)


# ---- rendering ---------------------------------------------------------------

def make_app():
    os.environ.setdefault("CHIMOL_SETTINGS_DIR", tempfile.mkdtemp(prefix="chimol-lodfid-"))
    from chimol.hosts.native.app import ChimolApp

    app = ChimolApp(size=(1280, 720), backend="offscreen")
    app.renderer._internal_gui._persist_enabled = False
    return app


def open_view(app, name: str):
    """Stream the view's container, framed; returns ``(container, state)`` or None."""
    file, factor = VIEWS[name]
    path = DEMO_CACHE / file
    if not path.exists():
        return None
    app.cmd.do("delete all")
    app.cmd.do("bg_color black")
    app.cmd.do(f"stream {path}")
    app.cmd.do("orient")
    app.cmd.do("zoom all")
    args = app.renderer.frame_arguments()
    container = args.get("container")
    state = list(app.renderer.get_view_state())
    state[11] = float(state[11]) * factor
    state[15] = float(state[15]) * factor
    return container, state


def render(app, device, container, state, detail: float, *, ss: int = 1,
           size=SIZE, budget: int | None = None, frames: int = 3, quads_only: bool = False):
    """``(image, stats)``: the container at ``detail`` output px, box-filtered from ``ss``x."""
    from chimol.render.wgpu_backend import WgpuMeshRenderer

    w, h = size
    renderer = WgpuMeshRenderer(w * ss, h * ss, device=device)
    renderer.antialias = "off"
    if quads_only:
        # The reference is drawn the way it always was: every row a quad
        # (PRD-130 L3's compute rasteriser off), so it measures the rasteriser
        # rather than agreeing with it.
        renderer.RASTER_PX = 0.0
    container.adaptive = False
    container.detail_px = float(detail) * ss
    saved_budget = container.budget_bytes
    if budget is not None:
        container.budget_bytes = int(budget)
    args = app.renderer.frame_arguments()
    scene = args.pop("scene")
    for key in ("chrome", "overlay", "viewport", "view_state"):
        args.pop(key, None)
    args["container"] = container
    image = None
    try:
        for _ in range(frames):
            image = renderer.render(scene, state, **args)
        stats = dict(container.stats)
    finally:
        container.budget_bytes = saved_budget
    return downsample(image, ss), stats


def frame_ms(app, device, container, state, detail: float, *, size=(1920, 1080),
             frames: int = 12, warmup: int = 4) -> float:
    """Synced median frame time at 1080p, as `tools/bench_render.py` measures it."""
    sys.path.insert(0, str(ROOT / "tools"))
    import bench_render  # noqa: PLC0415

    container.adaptive = False
    container.detail_px = float(detail)

    class _Fixed:
        pass

    args = app.renderer.frame_arguments()
    scene = args.pop("scene")
    args["container"] = container
    row = bench_render.time_frames(app, device, size, frames=frames, warmup=warmup,
                                   moving=False, fixed=(scene, args, state))
    return float(row["wall_median"])


def save_png(path: pathlib.Path, image: np.ndarray) -> None:
    from chimol.render.export import write_png  # noqa: PLC0415

    path.parent.mkdir(parents=True, exist_ok=True)
    write_png(str(path), image)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--views", nargs="+", default=list(VIEWS))
    parser.add_argument("--details", nargs="+", type=float, default=[12.0, 1.5])
    parser.add_argument("--save", default=None, help="directory for PNGs")
    parser.add_argument("--tag", default="", help="file name prefix for --save")
    parser.add_argument("--json", dest="out")
    parser.add_argument("--no-time", action="store_true", help="skip the 1080p timing")
    parser.add_argument("--cache", default=None,
                        help="the directory holding the containers (default: the demo cache)")
    parser.add_argument("--stats-only", action="store_true",
                        help="cut statistics only, no reference")
    a = parser.parse_args(argv)
    global DEMO_CACHE
    if a.cache:
        DEMO_CACHE = pathlib.Path(a.cache)

    sys.path.insert(0, str(ROOT / "tools"))
    import bench_render  # noqa: PLC0415

    device, info = bench_render.make_device()
    app = make_app()
    print(f"# adapter: {info.get('device', '?')}")
    rows = []
    for name in a.views:
        opened = open_view(app, name)
        if opened is None:
            print(f"{name}: container missing, skipped")
            continue
        container, state = opened
        ref = None
        if not a.stats_only:
            t0 = time.perf_counter()
            ref, rstats = render(app, device, container, state, REFERENCE_DETAIL,
                                 ss=REFERENCE_SS, budget=4 << 30, quads_only=True)
            print(f"{name}: reference in {time.perf_counter() - t0:.1f}s, "
                  f"{rstats.get('atoms', 0):,} rows, levels {rstats.get('levels')}")
            if a.save:
                save_png(pathlib.Path(a.save) / f"reference_{name}.png", ref)
        for detail in a.details:
            img, stats = render(app, device, container, state, detail)
            row = {"view": name, "detail_px": detail, "rows": int(stats.get("atoms", 0)),
                   "levels": stats.get("levels")}
            if ref is not None:
                row.update(score(img, ref))
            if not a.no_time:
                row["ms_1080p"] = frame_ms(app, device, container, state, detail)
            rows.append(row)
            parts = [f"{name:14s} detail {detail:5.2f}", f"rows {row['rows']:>10,}"]
            if ref is not None:
                parts += [f"luma {row['luma']:6.2f}", f"chroma {row['chroma']:5.2f}",
                          f"lattice {row['lattice']:7.1f}"]
            if "ms_1080p" in row:
                parts.append(f"{row['ms_1080p']:7.2f} ms")
            parts.append(f"levels {row['levels']}")
            print("  ".join(parts), flush=True)
            if a.save:
                save_png(pathlib.Path(a.save) / f"{a.tag}{'_' if a.tag else ''}{name}_detail{detail:g}.png", img)
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps({"adapter": info, "rows": rows}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
