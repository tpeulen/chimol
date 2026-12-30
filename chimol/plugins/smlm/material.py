"""Reproduce NPC demo assets from their published sources in the demo cache."""
from __future__ import annotations

import json
import sys
from pathlib import Path


def _require_backend(name: str, *, averaging: bool = True):
    """Stop before any download when this host cannot compute *name*.

    IMP.bff with SMLM support computes every NPC map and assembles the
    scaffold. Without it (a page, a desktop without imp-bff) the builders
    raise :class:`~chimol.plugins.demos.material.DemoDataUnavailable`, which
    is what sends ``resolve_structure`` to the frozen copy (:mod:`.frozen`)
    -- and they do so first, rather than after an 18 MB download. A page may
    have IMP.bff too (ChiSurf's has), but it cannot read the sources from their
    addresses, and its one thread would stand still for many minutes.
    """
    from ..demos.material import DemoDataUnavailable
    from .average import require_smlm_backend

    if sys.platform == "emscripten":
        raise DemoDataUnavailable(f"{name}: a page shows the packed result")
    try:
        if averaging:
            require_smlm_backend()
        else:
            from IMP import bff  # noqa: F401  -- the scaffold's assembly frame
    except (RuntimeError, ImportError) as exc:
        raise DemoDataUnavailable(f"{name}: {exc}") from exc


def _source(path: Path, url: str, name: str) -> Path:
    """`cache_source`, with a failed download said as unavailable material."""
    from ..demos.material import DemoDataUnavailable
    from .sources import cache_source

    try:
        return cache_source(path, url)
    except (OSError, RuntimeError, ValueError) as exc:
        if path.is_file():
            raise
        raise DemoDataUnavailable(f"{name}: could not fetch {url}: {exc}") from exc


def npc_component_specs():
    """Audited source-layer mappings, not camera-channel guesses."""
    return json.loads(Path(__file__).with_name("npc_components.json").read_text(encoding="utf-8"))["partner_sources"]


def build_npc_input(destination: Path):
    from ..demos.material import cache_dir
    from .sources import TUTORIAL_URL, write_localizations

    source_cache = cache_dir() / "npc_sources"
    source_cache.mkdir(parents=True, exist_ok=True)
    bundle = _source(source_cache / "tutorials_data.zip", TUTORIAL_URL, destination.name)
    destination.parent.mkdir(parents=True, exist_ok=True)
    write_localizations(bundle, source_cache, destination)
    return destination


def build_npc_scaffold(destination: Path):
    from ..demos.material import cache_dir
    from .sources import MODEL_URL, write_model

    _require_backend(destination.name, averaging=False)
    source_cache = cache_dir() / "npc_sources"
    source_cache.mkdir(parents=True, exist_ok=True)
    source = _source(source_cache / "7R5J.cif.gz", MODEL_URL, destination.name)
    destination.parent.mkdir(parents=True, exist_ok=True)
    write_model(source, destination)
    return destination


def build_npc_density(destination: Path):
    from ..demos.catalog import resolve_structure
    from .average import compute_average

    _require_backend(destination.name)
    source = Path(resolve_structure("npc_localizations.smlm.npz"))
    scaffold = Path(resolve_structure("npc_human_scaffold.ihm.npz"))
    compute_average(source, destination, reference=scaffold, angular_period_degrees=45)
    return destination


def build_component_density(destination: Path, component: str):
    from ..demos.catalog import resolve_structure
    from ..demos.material import DemoDataUnavailable, cache_dir
    from .paired import compute_paired_average
    from .sources import digest

    _require_backend(destination.name)
    spec = next((entry for entry in npc_component_specs() if entry["component"] == component), None)
    if spec is None:
        raise ValueError(f"No verified target-channel source for NPC component {component}")
    directory = cache_dir()/"npc_sources"/"ratiometric"
    directory.mkdir(parents=True, exist_ok=True)
    if spec.get("source_kind") == "assigned_raw_mat_channels":
        from .raw_nup62 import reproduce_csv

        try:
            source = reproduce_csv(directory/"nup62_raw")
        except RuntimeError as exc:  # no h5py, no curl, or a broken download
            raise DemoDataUnavailable(f"{destination.name}: {exc}") from exc
    else:
        source = _source(directory/spec["csv_file"], spec["url"], destination.name)
    if source.stat().st_size != spec["bytes"] or digest(source) != spec["sha256"]:
        raise ValueError(f"Published source checksum mismatch for {spec['csv_file']}")
    scaffold = Path(resolve_structure("npc_human_scaffold.ihm.npz"))
    compute_paired_average(source, destination, reference=scaffold,
                           reference_layer=spec["reference_layer"], target_layer=spec["target_layer"],
                           component=component, selection_column=spec.get("selection_column", "layer"),
                           source_metadata=spec, angular_period_degrees=45)
    return destination
