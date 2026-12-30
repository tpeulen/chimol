"""A frozen, compact copy of the NPC demo's *computed* material.

Why this exists
---------------
``smlm_npc`` shows six measured NPC densities around the human 7R5J scaffold.
None of that is shipped: it is computed on first use, from an 18 MB tutorial
archive on www.embl.de and RCSB's 7R5J, by IMP.bff's particle average
(:mod:`.material`). A page has neither IMP.bff (a C++ extension) nor a way to
read www.embl.de (no ``Access-Control-Allow-Origin``), so the demo could not
run there. The biofilm had the same problem and the same answer
(:mod:`chimol.io.rmf_snapshot`): ship the *result*, written down.

As computed, that result is about 25 MB compressed -- six float32 MRC maps
and 624,240 scaffold beads. Written down for what it is, it is under 2 MB:

- **each map as uint8** over its own ``[min, max]``: the error is at most
  half a quantum, ``1/510`` of the map's range, below anything the demo's
  iso-surface levels (a fraction of the maximum) can show;
- **the scaffold as its prototype and its eight operators**: 7R5J's
  assembly 1 is the deposited asymmetric unit (78,030 C-alpha beads) under
  eight exact rotations about the pore axis, and the assembled snapshot is
  written operator-major (``prototype_rows`` is the prototype tiled eight
  times). Operator 1 is the identity, so its rows are stored exactly; the
  others are rebuilt in float64 and rounded to float32 (6e-5 A at most).
  Every per-bead label is the prototype's tiled, and a chain's name is its
  label plus its operator, so those are rebuilt exactly.

A host that can compute the material still does; this is the fallback
:func:`chimol.plugins.demos.catalog.resolve_structure` takes when a builder
raises :class:`~chimol.plugins.demos.material.DemoDataUnavailable` (no
IMP.bff, or the sources cannot be downloaded). :func:`thaw` writes the
ordinary files -- an MRC map, an ``.ihm.npz`` snapshot -- under the demo
cache's ``frozen-<sha>`` directory, so every loader past that point is the
one the computed material goes through, and a thawed file never stands in for
a computed one in the cache.

``python -m chimol.plugins.smlm.frozen [SOURCE_DIR] [DESTINATION]``
writes the frozen copy from the computed cache and prints its size and
fidelity.
"""
from __future__ import annotations

import hashlib
import json
import pathlib

import numpy as np

__all__ = ["FROZEN_NAME", "MAP_NAMES", "SCAFFOLD_NAME", "MEMBERS", "freeze",
           "frozen_path", "read_map", "read_scaffold", "thaw", "fidelity"]

#: The shipped file, in ``chimol/data/demos``.
FROZEN_NAME = "npc_integrative.frozen.npz"

#: The six maps ``smlm_npc`` loads: Nup96, then the five paired partners.
MAP_NAMES = ("npc_average.mrc", "npc_elys_average.mrc", "npc_nup133_average.mrc",
             "npc_nup62_average.mrc", "npc_nup153_average.mrc", "npc_wga_average.mrc")
SCAFFOLD_NAME = "npc_human_scaffold.ihm.npz"
MEMBERS = MAP_NAMES + (SCAFFOLD_NAME,)

_FORMAT = "chimol.npc_frozen/1"
_LEVELS = 255


def _sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def _read_mrc(path: pathlib.Path):
    from ...io.mrc import MrcGrid  # noqa: PLC0415

    with MrcGrid(path) as grid:
        data = grid.read_region((0, 0, 0), grid.shape, (1, 1, 1)).astype(np.float32)
        return data, np.asarray(grid.origin, dtype=float), np.asarray(grid.step, dtype=float)


def freeze(source_dir, destination) -> dict:
    """Write the frozen copy of the material computed into *source_dir*.

    Returns
    -------
    dict
        The archive's metadata, with ``bytes`` (the file's size) added.
    """
    source_dir = pathlib.Path(source_dir)
    arrays: dict[str, np.ndarray] = {}
    meta: dict = {"format": _FORMAT, "maps": {}, "scaffold": {}}
    for name in MAP_NAMES:
        data, origin, step = _read_mrc(source_dir / name)
        if not np.allclose(step, step[0]):
            raise ValueError(f"{name}: voxels are not cubic ({step})")
        lo, hi = float(data.min()), float(data.max())
        span = hi - lo or 1.0
        arrays["map/" + name] = np.round((data - lo) / span * _LEVELS).astype(np.uint8)
        meta["maps"][name] = {"origin": origin.tolist(), "step": float(step[0]),
                              "min": lo, "max": hi,
                              "source_sha256": _sha256(source_dir / name)}

    path = source_dir / SCAFFOLD_NAME
    with np.load(path, allow_pickle=False) as archive:
        live = {key: archive[key] for key in archive.files}
    scaffold_meta = json.loads(str(live["__meta__"]))
    ops = live["operator_ids"].astype(np.int64)
    n = int(scaffold_meta["prototype_ca_count"])
    count = len(scaffold_meta["assembly_operators"])
    if not (len(ops) == n * count
            and np.array_equal(ops, np.repeat(np.arange(1, count + 1), n))
            and np.array_equal(live["prototype_rows"], np.tile(np.arange(n), count))):
        raise ValueError("the scaffold is not its prototype under its operators, operator-major")
    first = np.asarray(scaffold_meta["assembly_operators"]["1"], dtype=float)
    if not np.array_equal(first, np.eye(4)):
        raise ValueError("operator 1 is not the identity")
    chains = live["chains"]
    labels = np.asarray([c[:-1] for c in chains[:n]], dtype=chains.dtype)
    for key, value in live.items():
        if key in ("__meta__", "coords", "chains", "operator_ids", "prototype_rows"):
            continue
        if value.ndim != 1 or len(value) != n * count or not np.array_equal(value, np.tile(value[:n], count)):
            raise ValueError(f"scaffold column {key!r} is not the prototype's, tiled")
        arrays["scaffold/" + key] = value[:n]
    if not all(np.array_equal(chains[ops == k], np.char.add(labels, str(k)))
               for k in range(1, count + 1)):
        raise ValueError("a scaffold chain is not its label plus its operator")
    arrays["scaffold/coords"] = live["coords"][:n]
    arrays["scaffold/chain_labels"] = labels
    meta["scaffold"] = {"meta": str(live["__meta__"]), "count": count,
                        "dtypes": {key: str(value.dtype) for key, value in live.items()},
                        "source_sha256": _sha256(path)}
    destination = pathlib.Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination, __meta__=np.asarray(json.dumps(meta, sort_keys=True)), **arrays)
    meta["bytes"] = destination.stat().st_size
    return meta


def _meta(archive) -> dict:
    meta = json.loads(str(archive["__meta__"]))
    if meta.get("format") != _FORMAT:
        raise ValueError(f"not a frozen NPC archive: {meta.get('format')!r}")
    return meta


def read_map(frozen, name: str):
    """One map: ``(float32 [x, y, z] array, origin, step)``."""
    with np.load(frozen, allow_pickle=False) as archive:
        meta = _meta(archive)["maps"][name]
        quanta = archive["map/" + name]
    span = (meta["max"] - meta["min"]) or 1.0
    data = (quanta.astype(np.float64) * (span / _LEVELS) + meta["min"]).astype(np.float32)
    return data, np.asarray(meta["origin"], dtype=float), float(meta["step"])


def read_scaffold(frozen) -> dict[str, np.ndarray]:
    """The scaffold's arrays, under the keys and dtypes of the computed snapshot."""
    with np.load(frozen, allow_pickle=False) as archive:
        meta = _meta(archive)["scaffold"]
        part = {key.split("/", 1)[1]: archive[key] for key in archive.files
                if key.startswith("scaffold/")}
    count = int(meta["count"])
    scaffold_meta = json.loads(meta["meta"])
    centre = np.asarray(scaffold_meta["deposited_frame_center_A"], dtype=float)
    proto = part.pop("coords")
    deposited = proto.astype(np.float64) + centre
    coords = [proto]
    for k in range(2, count + 1):
        op = np.asarray(scaffold_meta["assembly_operators"][str(k)], dtype=float)
        coords.append((deposited @ op[:3, :3].T + op[:3, 3] - centre).astype(np.float32))
    n = len(proto)
    labels = part.pop("chain_labels")
    dtypes = meta["dtypes"]
    out = {"coords": np.concatenate(coords)}
    for key, value in part.items():
        out[key] = np.tile(value, count)
    out["chains"] = np.concatenate([np.char.add(labels, str(k)) for k in range(1, count + 1)])
    out["prototype_rows"] = np.tile(np.arange(n), count)
    out["operator_ids"] = np.repeat(np.arange(1, count + 1), n)
    out = {key: np.asarray(value, dtype=dtypes[key]) for key, value in out.items()}
    out["__meta__"] = np.asarray(meta["meta"])
    return out


def frozen_path() -> pathlib.Path | None:
    """The shipped frozen copy, if this install carries it."""
    from ..demos.catalog import DEMO_DIR  # noqa: PLC0415

    path = pathlib.Path(DEMO_DIR) / FROZEN_NAME
    return path if path.is_file() else None


def thaw(name: str, frozen=None, out_dir=None) -> pathlib.Path | None:
    """Write *name* from the frozen copy as the ordinary file, and return it.

    ``None`` when *name* is not one of :data:`MEMBERS` or there is no frozen
    copy. A thawed file is reused while the frozen copy it came from is the
    same (the directory carries that copy's sha256).
    """
    if name not in MEMBERS:
        return None
    frozen = pathlib.Path(frozen) if frozen is not None else frozen_path()
    if frozen is None:
        return None
    if out_dir is None:
        from ..demos.material import cache_dir  # noqa: PLC0415

        out_dir = cache_dir() / f"frozen-{_sha256(frozen)[:12]}"
    destination = pathlib.Path(out_dir) / name
    if destination.is_file() and destination.stat().st_size:
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    if name == SCAFFOLD_NAME:
        with open(partial, "wb") as handle:
            np.savez(handle, **read_scaffold(frozen))
    else:
        from ...io.mrc import write_mrc  # noqa: PLC0415

        data, origin, step = read_map(frozen, name)
        write_mrc(partial, data, origin, step)
    partial.replace(destination)
    return destination


def _same_metadata(first, second) -> bool:
    """Whether two notes on the scaffold say the same: numbers up to rounding, the pore axis as a line."""
    def same(a, b) -> bool:
        if isinstance(a, dict) and isinstance(b, dict):
            return a.keys() == b.keys() and all(same(a[key], b[key]) for key in a)
        if isinstance(a, list) and isinstance(b, list):
            return len(a) == len(b) and all(map(same, a, b))
        if isinstance(a, float) and isinstance(b, float):
            return abs(a - b) <= 1e-6 * max(1.0, abs(a))
        return a == b

    notes = [json.loads(str(value)) for value in (first, second)]
    for note in notes:  # any point of the axis, which runs along z, names it
        note["deposited_pore_axis_point_A"] = note["deposited_pore_axis_point_A"][:2]
    return same(*notes)


def fidelity(frozen, live_dir) -> dict:
    """How far the frozen copy is from the computed material in *live_dir*.

    Maps: the largest and mean absolute error over the map's range. Scaffold:
    the largest bead displacement (A) and whether every other column is equal.
    """
    live_dir = pathlib.Path(live_dir)
    report: dict = {"maps": {}}
    for name in MAP_NAMES:
        live, origin, step = _read_mrc(live_dir / name)
        thawed, t_origin, t_step = read_map(frozen, name)
        span = float(live.max() - live.min()) or 1.0
        error = np.abs(thawed.astype(np.float64) - live)
        report["maps"][name] = {
            "max_error_over_range": float(error.max() / span),
            "mean_error_over_range": float(error.mean() / span),
            "same_grid": bool(thawed.shape == live.shape and np.allclose(t_origin, origin)
                              and np.allclose(t_step, step)),
        }
    rebuilt = read_scaffold(frozen)
    with np.load(live_dir / SCAFFOLD_NAME, allow_pickle=False) as archive:
        live = {key: archive[key] for key in archive.files}
    report["scaffold"] = {
        "beads": int(len(live["coords"])),
        "max_bead_error_A": float(np.abs(rebuilt["coords"].astype(np.float64)
                                         - live["coords"]).max()),
        "other_columns_equal": all(
            np.array_equal(rebuilt[key], live[key]) and rebuilt[key].dtype == live[key].dtype
            for key in live if key not in ("coords", "__meta__")),
        "metadata_equal": _same_metadata(rebuilt["__meta__"], live["__meta__"]),
    }
    return report


def main(argv=None) -> int:
    """``python -m chimol.plugins.smlm.frozen [SOURCE_DIR] [DESTINATION]``."""
    import sys  # noqa: PLC0415

    from ..demos.catalog import DEMO_DIR  # noqa: PLC0415
    from ..demos.material import cache_dir  # noqa: PLC0415

    args = list(sys.argv[1:] if argv is None else argv)
    source = pathlib.Path(args[0]) if args else cache_dir()
    destination = pathlib.Path(args[1]) if len(args) > 1 else pathlib.Path(DEMO_DIR) / FROZEN_NAME
    meta = freeze(source, destination)
    print(f"{destination}: {meta['bytes']:,} bytes")
    print(json.dumps(fidelity(destination, source), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
