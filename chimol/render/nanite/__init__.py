"""Nanite-style virtualised geometry (PRD-129, section N).

Read from Karis, *A Deep Dive into Nanite Virtualized Geometry* (SIGGRAPH
2021) for its ideas; the code is chimol's own. The paper's vocabulary is kept
in the code so a reader can follow it:

- **cluster** -- a small run of primitives drawn and culled as one unit (64
  atoms: WP4's Morton runs, ``render/gpu_cull.py``);
- **DAG** / **hierarchy** -- clusters grouped and simplified into coarser
  parent clusters, recursively, up to one root. For atoms
  (:mod:`.atoms`) every parent merges its children's spheres into fewer,
  larger ones; spheres do not crack, so no boundary needs locking and the
  DAG is a tree;
- **error** -- each cluster's geometric error in object units (how far its
  spheres can be from the atoms they stand for), made monotone up the tree
  at build: ``parent.error >= max(child.error)``;
- **LOD sphere** -- a sphere that contains its children's LOD spheres, from
  which the error is projected to pixels;
- **cut** -- the clusters drawn this frame: a cluster is drawn iff
  ``projected_error(self) <= tau < projected_error(parent)``. Every cluster
  decides alone, in parallel, with no traversal; because the projected error
  is monotone up the tree, exactly one cluster on every root-to-leaf path
  passes, so the cut is seamless by construction;
- **tau** -- the pixel-error threshold, steered by the adaptive controller
  (:class:`.lod.TauController`, the PRD-128 WP17 ruling).

Modules: :mod:`.atoms` (the atom hierarchy, pure NumPy, so it also builds in
the page), :mod:`.lod` (projected error, the CPU reference of the cut, the
settings and the controller), :mod:`.container` (the streamed container: the
CPU plans residency, the GPU cuts).
"""
