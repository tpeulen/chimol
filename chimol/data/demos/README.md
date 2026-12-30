# ChiMOL demo scripts

Plain ChiMOL scripts, one command per line, run with `@`:

```text
@demos/cartoon.cml
```

The extension is **`.cml`**, chimol's own. The language is close to PyMOL's —
a PyMOL user reads a `.cml` file line for line — but it is not identical:
chimol has commands PyMOL lacks and rejects spellings PyMOL accepts, so the
files do not call themselves `.pml`. That extension promises a parser this is
not. A `.pml` script still opens and runs; chimol just names its own with its
own extension.

## Adding a demo

Drop a `*.cml` file in this directory — that is the whole change. The Demo
menu and the `demo` command list it automatically, reading its header:

```text
# title: What the menu shows
# note: The one-line description beside it.
```

A demo's material lives in `data/` beside the scripts, and **every file a
demo names must be there** (a test walks the scripts and checks). The
directory ships with the browser page, so it is what makes each demo run
where there is no checkout to walk to: the PDBs and
the biofilm frozen as `biofilm_growth.rmf.npz` -- the RMF reader's result
written down (`chimol/io/rmf_snapshot.py`) for a host that has neither the
RMF library nor the simulator that grows the colony. A host that *can* run
the simulator still does; the frozen copy is the fallback, not the source.
The bulk files (the trajectory `hgbp1_transition.dcd`, every 8th frame of
the test-data original, and the tomogram) are recorded in
`chimol/data/registry.json` instead and fetched on first use on the desktop;
the browser build packs them into its archive here
(`hosts/web/serve.py::registry_demo_files`) and refuses to build without them.

The menu's *order* is the one thing curated in code (see `_ORDER` in
`catalog.py`), because it is a tour — the plain view first, the specialist
tools last. A script not named there appends after the tour, alphabetically.

They exist for two reasons and both matter:

* **to try ChiMOL without a lot of clicking** — the Demo menu runs each of these,
  so the viewer can be exercised end to end in one action;
* **as a development harness.** Every line is a real command, so a demo that
  stops working is a command that stopped working. They are deliberately written
  in the command language rather than in Python: that is what makes
  them a test of *language parity* rather than of the internals.

Keep them short, keep them readable, and prefer commands a PyMOL user would
recognise. A demo is documentation that runs.

## Native SMLM NPC reconstruction

`npc_integrative` computes/reuses six colored measured component densities with
the human 7R5J scaffold. Target poses come only from their paired Nup96 reference;
WGA is a stain and Nup62 uses verified raw channels, not its duplicate/mixed CSV.
`npc_average.json` records the original tutorial reference data and
particle transforms. Bulk input snapshots, MRC maps and particle half maps stay
in the demo cache; `plugins/smlm/material.py` reproduces them from the public
LocMoFit tutorial and RCSB sources on first use. The source preparation tool is
`tools/build_npc_average_inputs.py`. See [the workflow](../../../docs/smlm.md).

Where that cannot run -- no IMP.bff, or no route to the sources, which is every
browser page -- the demo shows `npc_integrative.frozen.npz` (1.8 MB): the six
computed maps as uint8 over their range and the scaffold as its 7R5J prototype
under the eight assembly operators (`plugins/smlm/frozen.py`; error at most
1/510 of a map's range, 6e-5 A per bead). It is thawed into the demo cache's
`frozen-<sha>` directory, never over computed material. Rewrite it from a
computed cache with `python -m chimol.plugins.smlm.frozen`.

## The two files that are not here

A cryo-ET tomogram and a trajectory are 22 of the megabytes this directory
used to weigh, and they never change. They are published on the download host
instead of committed, and arrive on first use. The 44 KB single-pore SMLM
container ships beside its demo because fetching it would cost more than
carrying it:

```sh
python tools/data_registry.py --fetch     # bring them into the checkout
python tools/data_registry.py --verify    # check what is here against the sums
```

A demo that names one fetches it by itself (`chimol/plugins/demos/fetch.py`),
into the demo cache, checked against the sha256 in `chimol/data/registry.json`.
`CHIMOL_DATA_URL` points that at a mirror; `CHIMOL_DEMO_CACHE` moves the cache.
Adding a data file over half a megabyte means publishing it the same way --
`python tools/data_registry.py` records it, `--publish DIR` stages it for the
host -- and CI refuses a commit that carries one.
