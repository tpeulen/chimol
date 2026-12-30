"""Mesh clusters on the Nanite path: the gate, the DAG geometry, the CPU cut (PRD-129 N3).

A large opaque mesh (a molecular surface, an isosurface, a cartoon) is
replaced, for drawing, by its cluster DAG (:mod:`chimol.geometry.clusters`,
N2): every level's vertex rows in one vertex buffer and every cluster's
triangles in one index buffer. Per frame ``mesh_cull.wgsl`` keeps the
clusters on the cut (``own <= tau < parent``) that are inside the frustum,
compacts their indices, and the ordinary mesh pipeline draws them with one
``drawIndexedIndirect`` (:mod:`chimol.render.mesh_cull`).

The gate: ``nanite_meshes on`` (off by default -- the DAG of a 1.7M-triangle
surface is a build of seconds; see PRD-129 "Verified"), ``nanite`` on, and
at least ``nanite_mesh_min_triangles`` (200,000) triangles. Below it nothing
is built and nothing changes.
"""
from __future__ import annotations

import os

import numpy as np

from . import lod as nanite_lod

#: Triangles a mesh needs before it takes the cluster DAG.
MIN_TRIANGLES = 200_000
#: Floats (and u32 words) of one cluster record (``MeshCluster``).
RECORD_WORDS = 20


def _config() -> dict:
    return nanite_lod._config()


def enabled() -> bool:
    """``nanite_meshes on|off`` (default off) -- and ``nanite`` itself on."""
    if not nanite_lod.enabled():
        return False
    env = os.environ.get("CHIMOL_NANITE_MESHES")
    if env is not None:
        return env not in ("0", "off", "false")
    return bool(_config().get("meshes", False))


def min_triangles() -> int:
    env = os.environ.get("CHIMOL_NANITE_MESH_MIN")
    if env:
        return int(env)
    return int(_config().get("mesh_min_triangles", MIN_TRIANGLES))


def eligible(geom, kind: str, mode: str) -> bool:
    """Whether a mesh object is drawn from its cluster DAG."""
    # Opaque, or single-layer translucent (a depth prepass, then the blend:
    # both draw the same culled index list, so they agree on depth).
    if kind != "mesh" or mode not in ("opaque", "prepass", "blend") or not enabled():
        return False
    if geom.indices is None or getattr(geom, "instance_transforms", None) is not None:
        return False
    return int(np.asarray(geom.indices).size) // 3 >= min_triangles()


def _attributes(geom):
    """``(normals, extra)``: what a collapse carries with its vertex.

    ``extra`` stacks the colours and the occlusion column so both survive the
    simplification together.
    """
    n = int(geom.positions.shape[0])
    parts = []
    widths = []
    for name in ("colors", "occlusion"):
        value = getattr(geom, name, None)
        if value is None:
            widths.append(0)
            continue
        value = np.asarray(value, dtype=np.float32).reshape(n, -1)
        parts.append(value)
        widths.append(value.shape[1])
    extra = np.concatenate(parts, axis=1) if parts else None
    return geom.normals, extra, widths


def build(geom):
    """The cluster DAG of a mesh geometry (:func:`chimol.geometry.clusters.build`)."""
    from ...geometry import clusters  # noqa: PLC0415

    normals, extra, widths = _attributes(geom)
    dag = clusters.build(geom.positions, np.asarray(geom.indices).reshape(-1, 3),
                         normals=normals, colors=extra)
    dag.timings["widths"] = widths
    return dag


def dag_geometry(geom, dag):
    """A geometry drawing ``dag``'s rows: every level's vertices, every cluster's indices."""
    import dataclasses  # noqa: PLC0415

    widths = dag.timings.get("widths", [0, 0])
    colors = occlusion = None
    if dag.colors is not None:
        c = np.asarray(dag.colors, dtype=np.float32)
        if widths[0]:
            colors = np.ascontiguousarray(c[:, :widths[0]])
        if widths[1]:
            occlusion = np.ascontiguousarray(c[:, widths[0]:widths[0] + widths[1]])
            if occlusion.shape[1] == 1 and np.asarray(geom.occlusion).ndim == 1:
                occlusion = occlusion[:, 0].copy()
    normals = None if dag.normals is None else np.ascontiguousarray(dag.normals, dtype=np.float32)
    return dataclasses.replace(
        geom, positions=np.ascontiguousarray(dag.positions, dtype=np.float32),
        indices=np.ascontiguousarray(dag.indices, dtype=np.uint32),
        normals=normals, colors=colors, occlusion=occlusion,
        meta=dict(geom.meta, nanite_dag=True))


def records(dag) -> np.ndarray:
    """``(k, 20)`` cluster records (``MeshCluster`` in ``mesh_cull.wgsl``)."""
    k = dag.clusters
    out = np.zeros((k, RECORD_WORDS), dtype=np.float32)
    bits = out.view(np.uint32)
    out[:, 0:4] = dag.bounds
    out[:, 4:16] = dag.lod
    bits[:, 16] = np.asarray(dag.first, dtype=np.uint32)
    bits[:, 17] = np.asarray(dag.count, dtype=np.uint32)
    return out


def leaf_indices(dag) -> int:
    """The most indices any cut can draw: the leaves' (each group halves)."""
    return int(np.asarray(dag.count)[np.asarray(dag.level) == 0].sum())


def select(dag, eye, scale: float, ortho: bool, tau: float, planes=None) -> np.ndarray:
    """The CPU reference of ``cs_mesh_cut``: cut, then frustum."""
    keep = nanite_lod.select(np.asarray(dag.lod, dtype=np.float64), eye, scale, ortho, tau)
    if planes is not None:
        b = np.asarray(dag.bounds, dtype=np.float64)
        p = np.asarray(planes, dtype=np.float64)
        inside = np.all(b[:, :3] @ p[:, :3].T + p[:, 3] >= -b[:, 3:4], axis=1)
        keep &= inside
    return keep


# -- Lazy, cached builds (PRD-129 item 3) ------------------------------------
#
# The full DAG of 3J9M's 1.69M-triangle surface is ~32 s of NumPy; its leaves
# alone (the Morton split into 128-triangle clusters and their spheres) 1.4 s.
# So a mesh is first given its **leaves**: the cut over a leaf-only DAG is
# every leaf, which is the plain mesh's picture, and the frustum cull already
# pays (the close-ups). The simplified levels are built only when the camera
# could use them -- the median edge projects to under COARSEN_EDGE x tau
# pixels at the far side of the mesh -- and then:
#
# - from the disk cache when this mesh was built before (keyed by a hash of
#   what it is built from; ``CHIMOL_DAG_CACHE``, default
#   ``~/.cache/chimol/mesh_dag``, ``off`` disables it);
# - else in a background thread on the desktop while the leaves keep drawing;
#   synchronously where there are no threads (the page) or with
#   ``CHIMOL_DAG_THREAD=0``.

#: The full DAG is wanted once the median leaf edge projects under this many
#: tau at the mesh's far side. On 3J9M's surface the smallest level-1 group
#: error is 0.3x the median edge (the median 1x), so at 4 tau the first groups
#: are about to pass the cut.
COARSEN_EDGE = 4.0
#: Disk-cache entries kept (oldest dropped).
CACHE_ENTRIES = 8


def leaves(geom):
    """A leaf-only DAG: the clusters, no simplification (every cut is the leaves)."""
    from ...geometry import clusters  # noqa: PLC0415

    normals, extra, widths = _attributes(geom)
    dag = clusters.build(geom.positions, np.asarray(geom.indices).reshape(-1, 3),
                         normals=normals, colors=extra, max_levels=0)
    dag.timings["widths"] = widths
    return dag


def median_edge(geom, sample: int = 20000) -> float:
    """The median length of a sample of the mesh's triangle edges."""
    tri = np.asarray(geom.indices).reshape(-1, 3)
    if not len(tri):
        return 0.0
    t = tri[::max(len(tri) // sample, 1)]
    p = np.asarray(geom.positions, dtype=np.float64)
    return float(np.median(np.linalg.norm(p[t[:, 0]] - p[t[:, 1]], axis=1)))


def wants_levels(edge: float, sphere, cut) -> bool:
    """Whether the camera of ``cut`` could draw a simplified level."""
    if cut is None or edge <= 0.0:
        return False
    eye, scale, ortho, tau = cut
    if ortho:
        return edge * scale <= COARSEN_EDGE * tau
    far = float(np.linalg.norm(np.asarray(sphere[:3], np.float64) - np.asarray(eye, np.float64))
                + sphere[3])
    return edge * scale / max(far, 1e-9) <= COARSEN_EDGE * tau


def cache_dir():
    import pathlib  # noqa: PLC0415

    root = os.environ.get("CHIMOL_DAG_CACHE")
    if root == "off":
        return None
    return pathlib.Path(root) if root else pathlib.Path.home() / ".cache" / "chimol" / "mesh_dag"


def cache_key(geom) -> str:
    """A content hash of what the DAG is built from."""
    import hashlib  # noqa: PLC0415

    h = hashlib.sha1()
    for value in (geom.positions, geom.indices, geom.normals, getattr(geom, "colors", None),
                  getattr(geom, "occlusion", None)):
        if value is not None:
            a = np.ascontiguousarray(value)
            h.update(str((a.dtype.str, a.shape)).encode())
            h.update(memoryview(a).cast("B"))
    return h.hexdigest()


_FIELDS = ("positions", "normals", "colors", "indices", "first", "count", "bounds", "lod",
           "level", "group")


def load_cached(key: str):
    """The cached DAG for ``key``, or ``None``."""
    from ...geometry.clusters import MeshDAG  # noqa: PLC0415

    folder = cache_dir()
    if folder is None:
        return None
    try:
        with np.load(folder / f"{key}.npz") as data:
            fields = {name: data[name] for name in _FIELDS}
            widths = [int(x) for x in data["widths"]]
    except Exception:  # noqa: BLE001 - absent or unreadable: build instead
        return None
    for name in ("normals", "colors"):
        if fields[name].size == 0:
            fields[name] = None
    for name in ("first", "count", "level", "group"):
        fields[name] = fields[name].astype(np.intp)
    dag = MeshDAG(**fields)
    dag.timings["widths"] = widths
    dag.timings["cached"] = True
    return dag


def store_cached(key: str, dag) -> None:
    """Write ``dag`` to the disk cache (best effort)."""
    folder = cache_dir()
    if folder is None:
        return
    try:
        folder.mkdir(parents=True, exist_ok=True)
        arrays = {name: (getattr(dag, name) if getattr(dag, name) is not None else np.zeros(0))
                  for name in _FIELDS}
        tmp = folder / f"{key}.tmp.npz"
        np.savez(tmp, widths=np.asarray(dag.timings.get("widths", [0, 0])), **arrays)
        tmp.replace(folder / f"{key}.npz")
        entries = sorted(folder.glob("*.npz"), key=lambda p: p.stat().st_mtime)
        for old in entries[:-CACHE_ENTRIES]:
            old.unlink(missing_ok=True)
    except OSError:
        pass


_EXECUTOR = None


def submit(fn):
    """Run ``fn`` on the one background builder thread; returns its future."""
    global _EXECUTOR
    if _EXECUTOR is None:
        from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415

        _EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="chimol-dag")
    return _EXECUTOR.submit(fn)


def threaded() -> bool:
    """Whether a full DAG may be built in a background thread."""
    import sys  # noqa: PLC0415

    if sys.platform == "emscripten":
        return False
    return os.environ.get("CHIMOL_DAG_THREAD", "1") != "0"
