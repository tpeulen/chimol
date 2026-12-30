"""PRD-129 N1: the atom cluster hierarchy and its GPU cut.

The hierarchy (`render/nanite/atoms.py`) must be a valid Nanite DAG: errors
and LOD spheres monotone up the tree, so the cut -- every cluster with
``projected_error(self) <= tau < projected_error(parent)`` -- holds exactly
one cluster on every root-to-leaf path, from any camera. The GPU cut
(`cs_phase1`/`cs_inst_phase1` in `gpu_cull.wgsl`) must select what the CPU
reference selects: asserted on the instance count the GPU itself wrote into
the indirect buffer. And it must not pop: a slow zoom keeps every frame's
coverage within IoU 0.995 of the previous one, as without the hierarchy.
"""
from __future__ import annotations

import numpy as np
import pytest

from chimol.render.nanite import atoms, lod

ORTHO = [1, 0, 0, 0, 1, 0, 0, 0, 1, 0.0, 0.0, -400.0, 0.0, 0.0, 0.0, 100.0, 900.0, 45.0]
PERSPECTIVE = ORTHO[:17] + [-45.0]


def _blob(n=60000, seed=3):
    """A protein-dense lump: atoms on a jittered 1.5-unit lattice inside a ball."""
    rng = np.random.default_rng(seed)
    side = int(np.ceil((n * 6 / np.pi) ** (1 / 3))) + 2
    g = np.mgrid[0:side, 0:side, 0:side].reshape(3, -1).T.astype(float)
    g -= side / 2
    g = g[np.linalg.norm(g, axis=1) < side / 2][:n]
    pos = (g * 1.5 + rng.normal(scale=0.2, size=g.shape)).astype(np.float32)
    col = np.tile([[0.8, 0.3, 0.2, 1.0]], (len(pos), 1)).astype(np.float32)
    col[pos[:, 0] > 0] = (0.2, 0.4, 0.9, 1.0)
    return pos, np.full(len(pos), 1.0, np.float32), col


def _hierarchy(n=60000):
    from chimol.render.cluster import cluster_runs

    pos, rad, col = _blob(n)
    perm, _table = cluster_runs(pos, radii=rad.reshape(-1, 1))
    return atoms.build(pos, rad, col, None, perm)


def _paths(h, selected):
    """How many selected clusters lie on each leaf's root path."""
    leaves = np.flatnonzero(h.level == 0)
    count = np.zeros(len(leaves), dtype=int)
    node = leaves.copy()
    alive = np.ones(len(leaves), dtype=bool)
    while alive.any():
        count[alive] += selected[node[alive]]
        node = np.where(alive, h.parent[node], -1)
        alive = node >= 0
    return count


def test_errors_and_lod_spheres_are_monotone():
    h = _hierarchy()
    child = np.flatnonzero(h.parent >= 0)
    par = h.parent[child]
    assert (h.lod[par, 8] >= h.lod[child, 8]).all(), "a parent more exact than its child"
    gap = (np.linalg.norm(h.lod[par, :3] - h.lod[child, :3], axis=1)
           + h.lod[child, 3] - h.lod[par, 3])
    assert (gap <= 1e-3 * h.lod[par, 3]).all(), "a LOD sphere outside its parent's"
    assert (h.lod[h.level == 0, 8] == 0).all()
    assert (h.parent == -1).sum() == 1
    rows = h.clusters.view(np.uint32)[:, 5]
    assert int(rows[h.level == 0].sum()) == h.atoms
    # Each level has a quarter of the spheres of the one below, give or take.
    for lv in range(1, int(h.level.max()) + 1):
        below = int(rows[h.level == lv - 1].sum())
        here = int(rows[h.level == lv].sum())
        assert here <= below // 2, (lv, here, below)


@pytest.mark.parametrize("ortho", [False, True])
def test_the_cut_is_seamless_from_any_camera(ortho):
    """Exactly one cluster on every root-to-leaf path: no gap, no double draw."""
    h = _hierarchy()
    rng = np.random.default_rng(0)
    coarse = 0
    for _ in range(40):
        eye = rng.normal(size=3)
        eye *= rng.uniform(5.0, 4000.0) / np.linalg.norm(eye)
        tau = float(rng.uniform(0.25, 16.0))
        scale = float(rng.uniform(100.0, 2000.0)) * (0.02 if ortho else 1.0)
        sel = lod.select(h.lod, eye, scale, ortho, tau)
        assert (_paths(h, sel) == 1).all()
        coarse += int(sel[h.level > 0].sum())
    assert coarse > 0, "control: some cameras must select coarse clusters"


def test_merged_spheres_keep_the_error_they_claim():
    """Every atom lies within (its level-1 cluster's error) of that cluster's spheres."""
    h = _hierarchy(20000)
    rows = h.clusters.view(np.uint32)
    level1 = np.flatnonzero(h.level == 1)
    leaves_of = {p: np.flatnonzero(h.parent == p) for p in level1}
    for p in level1[:40]:
        first, count = int(rows[p, 4]), int(rows[p, 5])
        c = h.positions[first:first + count]
        r = h.radii[first:first + count]
        for leaf in leaves_of[p]:
            lf, lc = int(rows[leaf, 4]), int(rows[leaf, 5])
            a = h.positions[lf:lf + lc]
            ra = h.radii[lf:lf + lc]
            # protrusion of each atom out of the union of the coarse spheres
            d = np.linalg.norm(a[:, None, :] - c[None, :, :], axis=2) - r[None, :]
            out = (d.min(axis=1) + ra).max()
            assert out <= h.lod[p, 8] + 1e-3, (p, out, h.lod[p, 8])


# ---- the GPU cut ------------------------------------------------------------

wgpu = pytest.importorskip("wgpu")


@pytest.fixture(scope="module")
def device():
    from emtk.gpu import api as gpu_api

    try:
        adapter = gpu_api.gpu.request_adapter_sync(power_preference="high-performance")
        return adapter.request_device_sync()
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"no GPU adapter: {exc}")


@pytest.fixture
def gates(monkeypatch):
    from chimol.render import gpu_cull

    monkeypatch.setattr(gpu_cull, "MIN_ATOMS", 1000)
    monkeypatch.setattr(gpu_cull, "ENABLED", True)
    monkeypatch.setenv("CHIMOL_NANITE_MIN", "20000")
    monkeypatch.setenv("CHIMOL_NANITE", "1")
    return monkeypatch


def _packed(copies=None):
    from chimol.render import pack, scene

    pos, rad, col = _blob()
    instances = None
    if copies is not None:
        instances = scene.InstanceBlock(transforms=np.asarray(copies, dtype=np.float32))
    geom = scene.Geometry(kind="points", positions=pos, colors=col, radii=rad,
                          meta={"world_radius": True}, instances=instances)
    return pack.pack_scene(scene.Scene(objects=[scene.SceneObject("a", geom)],
                                       center=(0.0, 0.0, 0.0), radius=60.0))


def _drawn(renderer, device):
    culler = renderer._gpu_culler()
    (state,) = culler._objects.values()
    read = lambda buf: int(np.frombuffer(device.queue.read_buffer(buf), np.uint32)[1])  # noqa: E731
    return read(state["args"][0]) + read(state["args"][1]), state


def _cpu_rows(renderer, packed, state_vec, size, copies=None):
    """Rows the CPU reference cut draws (everything in view: no frustum loss)."""
    from chimol.core.camera.view_state import unpack_view_state  # noqa: F401

    geom = packed.objects[0].geometry
    _ext, h = renderer._nanite_geometry(geom)
    view, proj = renderer.__dict__["_nanite_probe"]
    eye, scale, ortho = lod.camera(view, proj, size[1])
    tau = renderer._nanite_tau()
    total = 0
    rows = h.clusters.view(np.uint32)[:, 5].astype(int)
    for m in (copies if copies is not None else [np.eye(4)]):
        m = np.asarray(m, dtype=float)
        s = float(np.max(np.linalg.norm(m[:3, :3], axis=0)))
        lodm = h.lod.astype(np.float64).copy()
        for a in (0, 4):
            lodm[:, a:a + 3] = lodm[:, a:a + 3] @ m[:3, :3].T + m[:3, 3]
            lodm[:, a + 3] *= s
        lodm[:, 8] *= s
        lodm[:, 9] = np.where(h.lod[:, 9] >= 1e37, h.lod[:, 9], h.lod[:, 9] * s)
        total += int(rows[lod.select(lodm, eye, scale, ortho, tau)].sum())
    return total, h


def _probe_camera(monkeypatch, renderer):
    """Record the view and projection the frame's cut was given."""
    original = lod.camera

    def spy(view, proj, height):
        renderer.__dict__["_nanite_probe"] = (np.array(view), np.array(proj))
        return original(view, proj, height)

    monkeypatch.setattr(lod, "camera", spy)


@pytest.mark.parametrize("fov_state", [ORTHO, PERSPECTIVE], ids=["ortho", "perspective"])
@pytest.mark.parametrize("tau", ["1", "6"])
def test_the_gpu_cut_draws_what_the_cpu_cut_selects(device, gates, fov_state, tau):
    from chimol.render.wgpu_backend import WgpuMeshRenderer

    gates.setenv("CHIMOL_NANITE_TAU", tau)
    packed = _packed()
    renderer = WgpuMeshRenderer(320, 240, device=device)
    _probe_camera(gates, renderer)
    renderer.render(packed, fov_state)          # first frame: no pyramid, no occlusion
    drawn, state = _drawn(renderer, device)
    want, h = _cpu_rows(renderer, packed, fov_state, (320, 240))
    assert drawn == want
    # The hierarchy is bound exactly when some coarse cluster can pass.
    coarse = want < h.atoms
    assert state["nanite"] or not coarse
    if tau == "6":
        assert coarse and state["nanite"], "control: tau 6 must coarsen this view"


def test_too_close_to_coarsen_pays_nothing(device, gates):
    """Above the gate but too near for any coarse cluster: WP4's plain path."""
    from chimol.render.wgpu_backend import WgpuMeshRenderer

    gates.setenv("CHIMOL_NANITE_TAU", "1")
    packed = _packed()
    near = list(PERSPECTIVE)
    near[11], near[15], near[16] = -90.0, 1.0, 400.0
    renderer = WgpuMeshRenderer(320, 240, device=device)
    image = renderer.render(packed, near)
    _drawn_rows, state = _drawn(renderer, device)
    assert not state["nanite"], "the hierarchy was bound where it cannot coarsen"
    gates.setenv("CHIMOL_NANITE", "0")
    plain = WgpuMeshRenderer(320, 240, device=device).render(packed, near)
    off = np.abs(image.astype(int) - plain.astype(int)).max(axis=2)
    # The two paths draw the rows in another order: where two spheres are equally deep, either
    # may win (one pixel of 76800 with Mesa's software driver on GitHub's machines).
    assert (off > 0).sum() <= 2, f"{int((off > 0).sum())} pixels differ, by up to {int(off.max())}"


def test_instanced_copies_cut_per_copy(device, gates):
    """Copies at different distances take different levels, as the CPU says."""
    from chimol.render.wgpu_backend import WgpuMeshRenderer

    gates.setenv("CHIMOL_NANITE_TAU", "3")
    copies = []
    for k, z in enumerate((0.0, -150.0, -400.0)):
        m = np.eye(4, dtype=np.float32)
        m[0, 3] = (k - 1) * 45.0
        m[2, 3] = z
        copies.append(m)
    packed = _packed(copies)
    renderer = WgpuMeshRenderer(320, 240, device=device)
    _probe_camera(gates, renderer)
    renderer.render(packed, PERSPECTIVE)
    drawn, state = _drawn(renderer, device)
    assert state["nanite"] and state["instanced"]
    want, h = _cpu_rows(renderer, packed, PERSPECTIVE, (320, 240), copies)
    assert drawn == want
    assert want < 3 * h.atoms


def _iou(a, b):
    x, y = a.any(-1), b.any(-1)          # the background is black
    return (x & y).sum() / max((x | y).sum(), 1)


def test_a_slow_zoom_does_not_pop(device, gates):
    """Through a zoom that crosses levels the cut adds no jump of its own.

    A pop is a frame-to-frame change the camera did not make. So at every
    step the coverage IoU between consecutive frames with the hierarchy must
    be within 0.005 of the same IoU without it, and every frame must keep
    IoU >= 0.98 with the full-detail frame of the same camera.
    """
    from chimol.render.wgpu_backend import WgpuMeshRenderer

    gates.setenv("CHIMOL_NANITE_TAU", "4")
    packed = _packed()
    lod_r = WgpuMeshRenderer(480, 360, device=device)
    ref_r = WgpuMeshRenderer(480, 360, device=device)
    prev = None
    worst_step, worst_ref = 1.0, 1.0
    cuts = set()
    for i in range(60):
        state = list(PERSPECTIVE)
        distance = 400.0 * (0.985 ** i)
        state[11], state[15], state[16] = -distance, max(distance - 120.0, 5.0), distance + 120.0
        gates.setenv("CHIMOL_NANITE", "1")
        image = lod_r.render(packed, state)
        cuts.add(_drawn(lod_r, device)[0])
        gates.setenv("CHIMOL_NANITE", "0")
        ref = ref_r.render(packed, state)
        assert ref.any(-1).mean() > 0.003, "control: the blob is in view"
        worst_ref = min(worst_ref, _iou(image, ref))
        if prev is not None:
            worst_step = min(worst_step, _iou(prev[0], image) - _iou(prev[1], ref))
        prev = (image, ref)
    assert len(cuts) > 5 and max(cuts) > 2 * min(cuts), "control: the zoom must change the cut"
    assert worst_step >= -0.005, worst_step
    assert worst_ref >= 0.98, worst_ref


def test_below_the_gate_nothing_changes(device, monkeypatch):
    """Under the size gate the hierarchy is never built and the frame is the same."""
    from chimol.render import gpu_cull
    from chimol.render.wgpu_backend import WgpuMeshRenderer

    monkeypatch.setattr(gpu_cull, "MIN_ATOMS", 1000)
    packed = _packed()
    monkeypatch.setenv("CHIMOL_NANITE", "0")
    off = WgpuMeshRenderer(320, 240, device=device).render(packed, PERSPECTIVE)
    monkeypatch.setenv("CHIMOL_NANITE", "1")
    monkeypatch.setenv("CHIMOL_NANITE_MIN", "200000")
    renderer = WgpuMeshRenderer(320, 240, device=device)
    on = renderer.render(packed, PERSPECTIVE)
    assert "_nanite_cache" not in renderer.__dict__
    assert np.array_equal(on, off)
