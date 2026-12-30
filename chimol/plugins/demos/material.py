"""Demo material ChiMOL makes for itself.

Most demos open a file: a PDB in the test data, or something fetched by
accession. One does not exist anywhere to be opened -- a simulation has to be
*run* -- and shipping a binary of its output would be a picture of a result
rather than the result. So it is generated on first use and cached, which keeps
the demo honest: what you watch is what the simulator produced on this machine,
and changing the model changes the demo.

The simulator is the agent-swarm framework that lives beside ChiSurf, driven by
a configuration file it ships. ChiMOL calls it and reads the RMF it writes;
nothing about the biology lives here.
"""

from __future__ import annotations

import logging
import os
import pathlib

logger = logging.getLogger(__name__)


class DemoDataUnavailable(RuntimeError):
    """Raised when a generated demo asset cannot be produced.

    Carries the reason, because the alternative -- returning a path that is not
    there -- surfaces as "cannot read file" and sends whoever hit it looking for
    a missing download.
    """


def cache_dir() -> pathlib.Path:
    """Where generated demo material is kept between sessions.

    Through :mod:`chimol.core.settings.dirs` rather than asking ChiSurf directly: it
    already resolves the same three cases (the env override a test sets,
    ChiSurf's directory when ChiSurf is there, a standalone fallback), and the
    temp-directory fallback here meant demo material was silently re-generated
    every session on a machine without ChiSurf.

    ``CHIMOL_DEMO_CACHE`` overrides it, for a machine whose home directory is
    not where the space is -- and for a test run, whose settings directory is a
    throwaway: the material is derived data, checked for staleness where it can
    go stale (:data:`GENERATED_DEMO_VALID`), so it outlives a settings reset.
    Without the override every run rebuilt each container, minutes apiece.
    """
    from ...core.settings.dirs import settings_dir  # noqa: PLC0415

    override = os.environ.get("CHIMOL_DEMO_CACHE", "").strip()
    directory = (pathlib.Path(override).expanduser() if override
                 else settings_dir(create=True) / "chimol_demos")
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _biofilm_config() -> pathlib.Path:
    """The shipped simulation configuration the biofilm demo runs."""
    import IMP.swarm

    return (
        pathlib.Path(IMP.swarm.__file__).resolve().parent
        / "examples"
        / "biofilm_growth.yaml"
    )


def build_biofilm(destination: pathlib.Path) -> pathlib.Path:
    """Grow a biofilm and write it where the demo expects it.

    Parameters
    ----------
    destination : pathlib.Path
        The ``.rmf`` the demo loads.

    Returns
    -------
    pathlib.Path
        ``destination``.

    Raises
    ------
    DemoDataUnavailable
        When the simulator is not importable, or the run failed.
    """
    try:
        from IMP.swarm.core.visual_runner import run_visual_swarm_from_yaml
    except Exception as exc:  # pragma: no cover - depends on the environment
        raise DemoDataUnavailable(
            "the agent-swarm simulator is not importable, so the biofilm demo "
            f"cannot be generated: {exc}"
        ) from exc

    config = _biofilm_config()
    if not config.is_file():  # pragma: no cover - a partial install
        raise DemoDataUnavailable(f"simulation configuration missing: {config}")

    logger.info("chimol: growing the biofilm demo into %s", destination)
    try:
        summary = run_visual_swarm_from_yaml(
            config, output_dir=destination.parent, verbose=False
        )
    except Exception as exc:
        raise DemoDataUnavailable(f"the biofilm simulation failed: {exc}") from exc

    written = pathlib.Path(summary["rmf_file"])
    if written != destination:
        written.replace(destination)
    return destination


#: The PetWorld model the streaming demo is built from, and how many times it
#: is placed. One copy is 3.45M atoms and ~63 MB of container; the lattice is
#: what turns a demo into a *gigastructure* demo without shipping one.
#: The **assembled** coarse-grained part. The all-atom part (`_2`) is 3.68 M
#: unique atoms plus 516,962 instance placements -- 2.389 billion atoms once
#: assembled, which is a 43 GB container. This one is 10.968 M atoms that are
#: all actually there, and it is the model YASARA's own picture shows.
CONTAINER_SOURCE = "postsynmushroom_1.cif.gz"
#: Extra lattice copies of the whole model, for a *scale* demo. Zero by
#: default: the container now holds the real structure at its real size, and
#: multiplying it was a stand-in for not having assembled it properly. Raise it
#: to benchmark beyond what the data provides.
CONTAINER_COPIES = 0


def build_container_stubby(destination: pathlib.Path) -> pathlib.Path:
    """The stubby postsynapse as a container; see :func:`build_container`."""
    return build_container(destination, source_name="postsynstubby_1.cif.gz")


def build_container_presynapse(destination: pathlib.Path) -> pathlib.Path:
    """The presynaptic bouton as a container; see :func:`build_container`.

    Loaded whole, its 15.4 M atoms as spheres took a 26 GB memory footprint
    and the operating system killed the viewer; the build peaks at 4 GB.
    """
    return build_container(destination, source_name="presynapse_1.cif.gz")


def build_container(destination: pathlib.Path,
                    source_name: str | None = None) -> pathlib.Path:
    """Write the streaming demo's `.chm.pto`, from a structure that ships.

    A container is the *same atoms in a different arrangement*: Morton-ordered,
    chunked, decimated into levels, 16 bytes a row. Shipping one would be
    shipping a copy of `postsynmushroom_2.cif.gz` in another format -- and a big
    one -- so it is built here on first use and cached beside the other
    generated material. Building is a minute or two once; opening it afterwards
    is milliseconds, which is the whole point of the format.

    The prototype is placed on a lattice (:data:`CONTAINER_COPIES`), because the
    demo is about *scale*: 8 copies is 27.6M atoms, more than any structure that
    ships, and the same code path takes 256 (see ``tools/chm_benchmark.py``).

    Raises
    ------
    DemoDataUnavailable
        When the source structure is not in any data directory, or the build
        failed.
    """
    from .catalog import data_dirs  # noqa: PLC0415

    wanted = source_name or CONTAINER_SOURCE
    source = None
    for directory in data_dirs():
        candidate = pathlib.Path(directory) / wanted
        if candidate.is_file():
            source = candidate
            break
    if source is None:
        # Not shipped: `resolve_structure` fetches PetWorld parts on demand, so
        # ask it rather than failing on a file that is one download away.
        from .catalog import resolve_structure  # noqa: PLC0415

        fetched = pathlib.Path(resolve_structure(wanted))
        source = fetched if fetched.is_file() else None
    if source is None:
        raise DemoDataUnavailable(
            f"{wanted} is not in any demo data directory; "
            "the streaming demo builds its container from it"
        )

    try:
        import numpy as np  # noqa: PLC0415

        from ...io.structure import _parse_mmcif_fast  # noqa: PLC0415
        from ...render.chm import (  # noqa: PLC0415
            CHUNK_ROW, build_chm, default_codec,
        )
    except Exception as exc:  # pragma: no cover - depends on the environment
        raise DemoDataUnavailable(f"cannot build a container here: {exc}") from exc

    logger.info("building the streaming demo's container from %s", source)
    try:
        payload = _parse_mmcif_fast(str(source))
        coords = np.asarray(payload.coords, dtype=np.float64)
        radii = (
            np.full(coords.shape[0], 1.7)
            if payload.atom_radii is None
            else np.asarray(payload.atom_radii, dtype=np.float64)
        )
        rgba = _element_rgba(payload)

        # The file's own assembly, when it has one: a PetWorld all-atom model
        # is a handful of objects repeated hundreds of thousands of times, and
        # `build_chm` takes exactly that. Used only when the run table accounts
        # for every atom -- a partial one would place some and drop the rest.
        objects = _assembly_objects(payload, coords.shape[0])

        lattice = None
        if CONTAINER_COPIES > 1:
            span = float((coords.max(axis=0) - coords.min(axis=0)).max())
            side = int(np.ceil(CONTAINER_COPIES ** (1 / 3)))
            lattice = np.array(
                [(x, y, z) for x in range(side) for y in range(side)
                 for z in range(side)],
                dtype=np.float64,
            )[:CONTAINER_COPIES] * (span * 1.05)
        # Written beside the destination and moved into place, so an interrupted
        # build does not leave a half-container that every later run trusts.
        partial = destination.with_name(destination.name + ".partial")
        # Compressed per chunk: 194 MB of chunk rows for the mushroom
        # postsynapse become 79, and the flythrough measures no slower --
        # residency decodes a chunk when it becomes resident and reuses it for
        # every frame it stays, so the codec is paid per chunk-in, not per
        # frame. *Which* codec is measured from the device this lands on: rows
        # arrive at `min(bandwidth x ratio, decode)`, so an NVMe wants lz4 and
        # anything slow wants brotli, and the cache directory here may be
        # either -- a symlink onto an SD card reads at 50 MB/s where the
        # internal disk does 3,011.
        # **How big the payload will be, so the codec choice knows what it is
        # asking of the build.** Level 0 is the atoms at 16 bytes a row and the
        # levels above it add about a fifth. Without this the selector saw only
        # read speed, measured the demo cache onto an SD card, and chose brotli
        # -- which reads fastest there and encodes at 0.3 MB/s, so a first run
        # sat for **283 seconds** with nothing on screen. That is not a slow
        # build, it is a demo that does not open.
        payload_mb = coords.shape[0] * CHUNK_ROW.itemsize * 1.2 / 1e6
        codec = default_codec(destination, payload_mb=payload_mb)
        logger.info("container codec %r for %s (%.0f MB of rows)",
                    codec or "none", destination, payload_mb)
        built = build_chm(coords, radii, rgba, None, partial, levels=9,
                          copies=lattice, objects=objects, source=source.name,
                          codec=codec)
        built.replace(destination)
    except Exception as exc:
        raise DemoDataUnavailable(f"building the container failed: {exc}") from exc
    return destination


def _assembly_objects(payload, n_atoms: int):
    """``[(first, count, placements)]`` from the payload, or ``None``.

    Returns ``None`` unless the object runs account for **every** atom. A
    partial table would instance the objects it knows about and silently drop
    the rest, which looks like a rendering bug rather than a loading one.
    """
    import numpy as np  # noqa: PLC0415

    bounds = payload.extras.get("object_bounds") or []
    instances = payload.extras.get("object_instances") or {}
    if not bounds or not instances:
        return None
    if sum(int(b["count"]) for b in bounds) != int(n_atoms):
        return None
    objects = []
    for bound in bounds:
        places = instances.get(int(bound["model"]))
        if places is None:
            return None
        placements = np.tile(np.eye(4), (len(places), 1, 1))
        placements[:, :3, :] = places
        objects.append((int(bound["first"]), int(bound["count"]), placements))
    return objects




def _element_rgba(payload) -> "np.ndarray":  # noqa: F821 - numpy imported by the caller
    """Per-atom colours, without a per-atom Python loop.

    ``core.colors`` builds this one atom at a time, which is a minute at 3.45M
    atoms and several at 27.6M.

    **Coarse-grained PetWorld: lipid grey, protein coloured.** The file says
    which is which, in ``label_atom_id``: every bead is labelled ``MEM`` or
    ``PROT``. That is worth stating, because the version before this one
    *inferred* it from pseudo-element abundance -- ``OC``/``O5``/``O6`` are
    83.6% of the atoms, so they were taken to be the envelope -- and the
    inference was wrong. ``MEM`` uses **only** ``OC``, and ``PROT`` uses all
    eight symbols *including* ``OC``, so that rule painted protein beads as
    membrane and split the membrane across three greys. It resembled the
    published figure closely enough to pass a glance, which is how it survived
    one.

    Every object is a membrane protein *with its own rhombic membrane patch*,
    so colouring per object paints the envelope as confetti. Colour the lipid
    grey and let each object's protein take its own colour: one continuous
    envelope, studded -- which is what YASARA's figures show.
    """
    import numpy as np  # noqa: PLC0415

    n = int(np.asarray(payload.coords).shape[0])
    rgba = np.zeros((n, 4), dtype=np.float32)
    rgba[:, :3], rgba[:, 3] = 0.8, 1.0
    atoms = getattr(payload, "atoms", None)
    fields = () if atoms is None else (atoms.dtype.names or ())

    # Keyed off the *residue* name, which is `PET` for every coarse bead, not
    # off a coverage threshold over the categories. The first version required
    # `MEM|PROT` to be 90% of atoms; this model is 89.0% -- because 1.2 million
    # beads are `RNA` (the ribosomes) -- so the branch silently did not fire
    # and every atom fell through to the element table and came out the default
    # grey. A threshold that has to be *just* right to enable a code path will
    # eventually be just wrong, and say nothing when it is.
    def _column(name):
        """One column of the atom table, made contiguous **once**.

        `payload.atoms` is memory-mapped and 136 bytes a row -- 1.5 GB for this
        model -- so reading a 24-byte field is a strided walk of the whole file,
        and it costs the same whether the expression is `col == "MEM"` or
        `np.char.strip(col.astype("U8"))`: measured at **18 s a column**, of
        which the comparison is 0.16. Three columns were 55 s of a 99 s rebuild.
        Gather each one once and every test after it is free.
        """
        return np.ascontiguousarray(atoms[name])

    if "atom_name" in fields and "res_name" in fields:
        kinds = _column("res_name")
        # `np.unique` here would sort ten million strings to find five values;
        # a direct comparison on the contiguous copy is two tenths of a second.
        if (kinds == "PET").mean() > 0.5:
            names = _column("atom_name")
            lipid = names == "MEM"
            rgba[lipid, :3] = (0.74, 0.74, 0.76)
            # Nucleic beads get one colour of their own: they are compact
            # bodies inside the cytosol, not studs in the envelope.
            nucleic = names == "RNA"
            rgba[nucleic, :3] = (0.80, 0.62, 0.32)
            protein = np.flatnonzero(~(lipid | nucleic))
            bounds = payload.extras.get("object_bounds") or []
            if len(bounds) > 1 and protein.size:
                palette = np.array([
                    (0.35, 0.56, 0.29), (0.62, 0.24, 0.24), (0.74, 0.70, 0.36),
                    (0.30, 0.45, 0.62), (0.45, 0.66, 0.33), (0.55, 0.35, 0.60),
                    (0.85, 0.55, 0.25), (0.30, 0.60, 0.58),
                ], dtype=np.float32)
                # Which object each protein bead belongs to, from the run
                # boundaries -- one searchsorted rather than a loop per object.
                starts = np.array([int(b["first"]) for b in bounds], dtype=np.int64)
                owner = np.searchsorted(starts, protein, side="right") - 1
                rgba[protein, :3] = palette[owner % len(palette)]
            elif protein.size:
                rgba[protein, :3] = (0.35, 0.56, 0.29)
            return rgba

    if "element" not in fields:
        return rgba
    table = {
        "C": (0.50, 0.55, 0.55), "N": (0.19, 0.31, 0.97), "O": (1.00, 0.05, 0.05),
        "S": (0.90, 0.78, 0.20), "P": (1.00, 0.50, 0.00), "H": (0.90, 0.90, 0.90),
    }
    # One gather, then one cheap comparison per symbol -- six of them, against
    # a contiguous copy. The strided read is what costs; the tests do not.
    element = _column("element")
    for symbol, colour in table.items():
        hit = element == symbol
        if hit.any():
            rgba[hit, :3] = colour
    return rgba



def _container_is_current(path: pathlib.Path) -> bool:
    """Whether a cached `.chm.pto` was built by the format this build speaks.

    Generated material is cached until it is deleted, which is right for a
    simulation and wrong for a *format*: bump the container version and every
    machine that had run the demo once would open a file the reader refuses.
    """
    try:
        from ...render.chm import CHM_VERSION, ChmIndex  # noqa: PLC0415

        index = ChmIndex.open(path)
        try:
            return int(index.meta.get("version", -1)) == CHM_VERSION
        finally:
            index.close()
    except Exception:  # noqa: BLE001 - unreadable is as stale as out of date
        return False


#: Cached material that can go *stale* rather than merely missing: ``{name:
#: predicate}``. A name with no entry here is only ever built once.
GENERATED_DEMO_VALID = {
    "postsynmushroom.chm.pto": _container_is_current,
    "postsynstubby.chm.pto": _container_is_current,
    "presynapse.chm.pto": _container_is_current,
}

#: Demo files that are produced rather than shipped: ``{name: builder}``. The
#: name is what a demo script says, so ``load biofilm_growth.rmf`` reads like
#: any other load.
GENERATED_DEMO_DATA = {
    "biofilm_growth.rmf": build_biofilm,
    "postsynmushroom.chm.pto": build_container,
    "postsynstubby.chm.pto": build_container_stubby,
    "presynapse.chm.pto": build_container_presynapse,
}

# Native SMLM products are generated from the paper's published sources on
# first use. Bulk snapshots/maps need not be committed or uploaded elsewhere.
from ..smlm.material import build_npc_input, build_npc_scaffold, build_npc_density

GENERATED_DEMO_DATA.update({
    "npc_localizations.smlm.npz": build_npc_input,
    "npc_human_scaffold.ihm.npz": build_npc_scaffold,
    "npc_average.mrc": build_npc_density,
})

# These bulk maps are reproducible products, not committed binary fixtures.
from ..smlm.material import build_component_density

for _component in ("Elys", "Nup133", "Nup62", "Nup153", "WGA"):
    GENERATED_DEMO_DATA[f"npc_{_component.lower()}_average.mrc"] = (
        lambda destination, component=_component: build_component_density(destination, component))


# A frozen copy of the computed NPC material ships in `data/demos`
# (`smlm/frozen.py`): when a builder above raises
# `DemoDataUnavailable` -- no IMP.bff, or no route to the sources, which is
# every page -- `catalog.resolve_structure` thaws the file from it instead.
#: ``{name: thaw}``: material that has a shipped frozen copy to fall back to.
from ..smlm.frozen import MEMBERS as _NPC_FROZEN, thaw as _thaw_npc

FROZEN_DEMO_DATA = {name: _thaw_npc for name in _NPC_FROZEN}


def generated_demo_path(name: str) -> pathlib.Path | None:
    """Return the cached path of a generated demo file, building it if needed.

    Parameters
    ----------
    name : str
        File name as a demo script writes it.

    Returns
    -------
    pathlib.Path or None
        The file, or ``None`` when *name* is not one this module makes.

    Raises
    ------
    DemoDataUnavailable
        When it is one this module makes and making it did not work.
    """
    builder = GENERATED_DEMO_DATA.get(name)
    if builder is None:
        return None
    destination = cache_dir() / name
    still_good = GENERATED_DEMO_VALID.get(name)
    if destination.is_file() and (still_good is None or still_good(destination)):
        return destination
    return builder(destination)


__all__ = [
    "CONTAINER_COPIES",
    "GENERATED_DEMO_VALID",
    "CONTAINER_SOURCE",
    "DemoDataUnavailable",
    "GENERATED_DEMO_DATA",
    "FROZEN_DEMO_DATA",
    "build_biofilm",
    "build_container",
    "build_container_presynapse",
    "build_container_stubby",
    "cache_dir",
    "generated_demo_path",
]
