"""A frozen RMF: everything :func:`chimol.io.rmf.load_rmf_full` returns, as ``.npz``.

Why this exists
---------------
Reading an RMF needs the RMF library -- a C++ extension that a browser page
does not have and cannot get -- and one shipped demo (the biofilm) opens an
RMF that is *computed* on first use by a simulator the page has even less
of. So a host without RMF could list that demo and never run it.

The reader's result, however, is plain data: coordinate frames, radii,
colours, an atom table, and a hierarchy of dataclasses. Written out as
arrays and JSON it reads back on any host in one ``numpy.load``, and the
loader path past that point (:func:`chimol.io.structure._parse_rmf`) is the
same one the live library feeds -- so a frozen RMF gets the bead
depiction, the hierarchy panel and the trajectory controls without a second
reader learning any of them.

The file is ``<name>.rmf.npz``. Beside a real ``.rmf`` it is a cache a host
without RMF falls back to; on its own it is the demo material a page ships.

Only what the demo path needs is guaranteed round-trip exact: arrays,
strings, numbers, ``None``, and the hierarchy. Anything else in the dict is
kept if it is JSON-serialisable and dropped (with a debug log) if it is not.
"""
from __future__ import annotations

import dataclasses
import json
import logging
import pathlib
from typing import Any

import numpy as np

from ..core.model.hierarchy import HierarchyNode

__all__ = ["SNAPSHOT_SUFFIX", "is_snapshot", "read_rmf_snapshot", "write_rmf_snapshot"]

logger = logging.getLogger(__name__)

#: The compound suffix a frozen RMF carries.
SNAPSHOT_SUFFIX = ".rmf.npz"

#: Format tag written into every snapshot, checked on read.
_FORMAT = "chimol.rmf_snapshot/1"

#: Hierarchy fields carried per node. ``parent`` is rebuilt on read.
_NODE_FIELDS = (
    "name", "rmf_index", "node_type", "parent_index", "chain_id",
    "res_num", "res_type", "copy_index", "radius", "atom_indices",
)


def is_snapshot(path) -> bool:
    """Whether *path* names a frozen RMF."""
    return str(path).lower().endswith(SNAPSHOT_SUFFIX)


def _node_to_dict(node: HierarchyNode) -> dict[str, Any]:
    out = {name: getattr(node, name, None) for name in _NODE_FIELDS}
    out["atom_indices"] = [int(i) for i in (node.atom_indices or [])]
    out["children"] = [_node_to_dict(child) for child in node.children]
    return out


def _node_from_dict(data: dict[str, Any], parent: HierarchyNode | None = None) -> HierarchyNode:
    fields = {name: data.get(name) for name in _NODE_FIELDS}
    fields["name"] = str(fields.get("name") or "")
    fields["rmf_index"] = int(fields.get("rmf_index") if fields.get("rmf_index") is not None else -1)
    fields["node_type"] = str(fields.get("node_type") or "PARTICLE")
    fields["atom_indices"] = [int(i) for i in (fields.get("atom_indices") or [])]
    node = HierarchyNode(parent=parent, **fields)
    node.children = [_node_from_dict(child, node) for child in (data.get("children") or [])]
    return node


def _jsonable(value: Any) -> Any:
    """*value* as something ``json.dumps`` takes, or raise ``TypeError``."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if dataclasses.is_dataclass(value):
        return _jsonable(dataclasses.asdict(value))
    raise TypeError(f"not serialisable: {type(value).__name__}")


def write_rmf_snapshot(data: dict[str, Any], path) -> pathlib.Path:
    """Freeze the dict :func:`chimol.io.rmf.load_rmf_full` returned.

    Parameters
    ----------
    data : dict
        The reader's result.
    path : str or pathlib.Path
        Destination; ``.rmf.npz`` is appended when missing.

    Returns
    -------
    pathlib.Path
        Where it was written.
    """
    path = pathlib.Path(path)
    if not is_snapshot(path):
        # `x.rmf` freezes to `x.rmf.npz` (the sidecar the reader looks for);
        # anything else gets the whole compound suffix.
        tail = ".npz" if path.name.lower().endswith(".rmf") else SNAPSHOT_SUFFIX
        path = path.with_name(path.name + tail)

    arrays: dict[str, np.ndarray] = {}
    meta: dict[str, Any] = {"format": _FORMAT, "none": [], "json": {}}
    for key, value in data.items():
        if key == "hierarchy":
            meta["hierarchy"] = _node_to_dict(value) if value is not None else None
            continue
        if value is None:
            meta["none"].append(key)
            continue
        if isinstance(value, np.ndarray):
            array = value
            if array.dtype == object:
                # Residue names come out as an object array of str.
                array = np.asarray([str(v) for v in array.ravel()]).reshape(array.shape)
            arrays[key] = array
            continue
        try:
            meta["json"][key] = _jsonable(value)
        except TypeError:
            logger.debug("rmf snapshot: dropping %r (%s)", key, type(value).__name__)
    arrays["__meta__"] = np.asarray(json.dumps(meta))
    np.savez_compressed(path, **arrays)
    return path


def read_rmf_snapshot(path) -> dict[str, Any]:
    """Read a frozen RMF back into the reader's dict shape.

    Parameters
    ----------
    path : str or pathlib.Path

    Returns
    -------
    dict
        What :func:`chimol.io.rmf.load_rmf_full` would have returned.

    Raises
    ------
    ValueError
        When the file is not a snapshot this module wrote.
    """
    with np.load(pathlib.Path(path), allow_pickle=False) as archive:
        if "__meta__" not in archive.files:
            raise ValueError(f"{path} is not a chimol RMF snapshot")
        meta = json.loads(str(archive["__meta__"]))
        if meta.get("format") != _FORMAT:
            raise ValueError(f"{path}: unknown snapshot format {meta.get('format')!r}")
        data: dict[str, Any] = {}
        for key in archive.files:
            if key == "__meta__":
                continue
            data[key] = archive[key]
    for key in meta.get("none", []):
        data[key] = None
    data.update(meta.get("json", {}))
    hierarchy = meta.get("hierarchy")
    data["hierarchy"] = _node_from_dict(hierarchy) if hierarchy is not None else None
    return data
