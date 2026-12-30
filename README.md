# Chimol — a highly opinionated 3D viewer for ChiSurf

## ▶ [Use it now in your browser](https://tpeulen.github.io/chimol/) – nothing to install

[![ChiMOL running in a browser](docs/images/browser.png)](https://tpeulen.github.io/chimol/)

**Click the picture: ChiMOL opens at <https://tpeulen.github.io/chimol/>.** It is
ChiMOL itself, run in the page by Pyodide; only calculations with IMP.bff (accessible volumes of
dyes) need the installed version. The first start downloads about 40 MB.

- **Open a structure:** type `fetch 1crn`, or drop a file on the view.
- **See what it can do:** the **Demo** menu, or `help` for the commands.
- **Your files stay on your computer.** There is no server that receives them.
- **You need** a browser with WebGPU, for example a current Chrome or Edge.

## What it is

Chimol is ChiSurf's molecular viewer (class name `Viewer`). It is
deliberately opinionated, and it borrows from three places on purpose:
**ChimeraX** for how a viewer should handle volumes, surfaces and large
assemblies; **PyMOL** for the command language, the selection algebra and the
representation model; and **Dear ImGui** for the interface, which is drawn
inside the viewport rather than assembled out of toolkit widgets.

## Why it exists

It was not written because the world needs another molecular viewer. It was
written because the viewer this project needed did not exist:

- **It has to run on the web, in Python, without compiling anything.** The
  target is a Pyodide-capable stack: no C extension to build, no native
  toolkit to ship, no per-platform wheel. That single constraint is the reason
  the interface is drawn as quads through a six-operation painter rather than
  built from a toolkit's widgets, and the reason the renderer talks WebGPU.
- **It has to be embeddable — in a web app and in Python.** A viewer that can
  only be a window is not much use inside an analysis tool. Chimol is a
  renderer with hosts around it: a desktop window, a browser page and a notebook
  output, all driving the same code. Inside ChiSurf it draws into ChiSurf's own
  window.
- **It has to scale to large integrative models.** Not one protein — nuclear
  pores, bead models, assemblies with millions of copies of a handful of
  shapes. That is a different engineering problem from drawing a single PDB
  entry well, and it is the one that decides the architecture.

## What it is not

**It is not trying to replace anything.** ChimeraX and PyMOL are mature,
excellent and enormous; this is a personal project inside a larger one, and it
learns from them rather than competing with them. Where chimol
does something differently it is because of the constraints above, not because
the reference got it wrong — and where it simply has less, that is expected.
Use PyMOL or ChimeraX for what they are good at. 

## Features

- [SMLM scoring and 3D particle averaging](docs/smlm.md): native BFF Gaussian
  spatial trees and rotational particle registration, with computed NPC density
  controlled through the standard density viewer.

- Cartoon, trace, atoms, sticks, surface, and dots render modes with
  ambient occlusion and configurable profiles.
- Integrated sequence panel for residue selection, coloring, and alignment.
- Basic selections: click-pick residue/atom, rectangular drag-select.
- Trajectories (DCD), MRC maps, and RMF frames when the `RMF` library is
  installed.
- Secondary-structure assignment using a lightweight DSSP-like algorithm
  (no external DSSP binary required).
- Runs inside ChiSurf, in its own desktop window (`python -m chimol`), in a
  browser and in a notebook.

## Scripts, CI and agents

chimol runs headless with structured results, and as an MCP server so an AI
agent can drive it -- or drive the window you are looking at. See
[docs/agents.md](docs/agents.md).

```sh
chimol run 1crn -e "as cartoon; color ss; orient" --png crn.png   # exit 1 on error
chimol run figure.cml --json                                      # results as JSON
chimol commands surface; chimol describe png                      # the catalog
chimol mcp                                                        # an MCP server, for agents
chimol 1crn.pdb -c "agent on"                                     # ...in this window
```

## Quickstart (ChiSurf)

1. Launch ChiSurf and open **Structure → Modelling → ChiMOL**.
2. Click **Open** and choose a PDB/mmCIF/trajectory.
3. Toggle representations (Cartoon/Atoms/Sticks/Trace/Dots/Surface) from the toolbar.
4. Color by secondary structure or sequence gradient using the color buttons.
5. Use the sequence panel to select residues; selections sync to 3D.

## Quickstart (standalone)

```bash
pip install "chimol[desktop]"
chimol                       # a window
chimol 1abc.cif              # ... with a file
```

## Quickstart (Jupyter notebooks)

```python
from chimol import NotebookViewer

view = NotebookViewer("protein.pdb", height=600)
view.do("as cartoon; color chain")
view
```

The output is an interactive WebGPU viewer using the same engine, commands,
menus and picking as the browser app. No notebook extension or separate
server is needed. Local input files are embedded in the output; Pyodide,
NumPy and Pillow load from the CDN. Use a trusted notebook in a WebGPU browser
on HTTPS or localhost. Building the bundle requires `ihm`, as for the browser
host (`pip install ihm` if it is absent).

You can also use `NotebookViewer().fetch("1crn").do("as cartoon")`, load
in-memory PDB/mmCIF or binary map data, and export an HTML viewer for embedding
in another web app. Each display is a snapshot: Python changes affect the
next display; the already displayed viewer remains independently interactive.

Use `NotebookViewer("protein.pdb", minimal=True)` for just the molecule, or add
`command_line=True` to retain command entry. Demos are omitted by default to
speed up startup and reduce output from about 28 MB to 4.7 MB; use
`include_demos=True` to include them.

Outputs in the same notebook page now share Pyodide startup while keeping
independent viewer state. Use `shared_runtime=False` for an independent runtime.

See [the notebook example](examples/notebook_embedding.ipynb) and
[the embedding guide](docs/notebooks.md) for details.

## Dependencies

- Python 3.10 or later.
- `pip install chimol` brings `emtk` (the interface), `numpy`, and `zstandard`, `lz4`
  and `Brotli` (the compression of streaming containers).
- `pip install "chimol[desktop]"` adds what draws on the desktop: `wgpu`, `rendercanvas`,
  `glfw` for a window (without it chimol renders offscreen) and `Pillow` to save pictures.
  In a browser Pyodide and the page provide these.
- Optional:
  - `IMP.bff` for accessible volumes and the SMLM averages, `RMF` for RMF files.
  - `ihm` to open integrative models from mmCIF and to build the browser and
    notebook bundle.
  - `h5py` for HDF5 volumes and localisation tables, `tifffile` for OME-TIFF.
  - `ptpython` for the terminal prompt (`python -m chimol cli`); without it the
    prompt is a plain input line.

## Configuration

- Display parameters (cartoon thickness, colors, AO strength, etc.) are read from
  `chimol_display.json` in the settings directory: `$CHIMOL_SETTINGS_DIR` when it is
  set, ChiSurf's settings directory inside ChiSurf, else `~/.chimol`. The defaults
  are in `chimol/core/settings/chimol_display.json`.
- The interface has the look of one of emtk's themes: `dark` (the default), `light`,
  or the square `classic_dark` and `classic_light`. Choose it in **Display → Theme** or
  with `set internal_gui_theme, light`; `auto` leaves the choice to emtk. The environment
  variable `EMTK_THEME` sets it for one run. Inside ChiSurf, ChiMOL has ChiSurf's theme.
- `set internal_gui_scale, 1.5` makes the whole interface larger. The colours of the info
  panel are the theme's until `info_text_color`, `info_backdrop_color` or
  `info_border_color` is set; `default` gives them back to the theme.
- A theme changes the windows, menus and buttons only. The scene, its labels and every
  saved picture stay as they are.

## Developer notes

- Tests live under `tests/`:
  ```bash
  pip install -e ".[test]"
  python -m pytest tests
  ```
  The tests of ChiMOL inside ChiSurf are in ChiSurf, under
  `chisurf/plugins/chimol/test/`.
- The tree (see `docs/development.md` for the layering rules and the plugin API):
  `core/` (object model, services, `viewer.py`), `render/` (WebGPU backend,
  pipelines, WGSL in `render/wgsl/`), `ui/` (in-viewport UI on `emtk/`),
  `viewport/` (host events -> engine), `commands/` (the command language),
  `io/` (readers, fetch), `plugins/` (the plugin API and the in-tree plugins),
  `hosts/{native,web,notebook}` (the windows), `agent/` (chimol for programs),
  `geometry/`, `analysis/`, `data/`.
- Extending chimol: a plugin registers commands, menus, panels,
  representations, shaders, file formats, fetch sources, settings and keys
  through `chimol.plugins.api.PluginAPI` (entry-point group `chimol.plugins`).
- `python -m chimol` runs the desktop window; the browser
  page is `python -m chimol.hosts.web.serve` (emtk's browser host,
  `emtk.web`, with chimol's bundle).

## Credits

Chimol is not an original design. It is a molecular viewer, and molecular
viewers are a solved problem with thirty years of accumulated decisions behind
them. What is taken over from other programs is named here and in
[`NOTICE`](NOTICE).

### Molecular viewers

- **[PyMOL](https://github.com/schrodinger/pymol-open-source)** (Schrödinger,
  Inc.; open-source PyMOL licence) — the command language is PyMOL's. Command
  names, the selection-algebra grammar (`byres`, `within`, `expand`, the
  `and`/`or`/`not` precedence), the representation model, the settings and the
  menu layout follow it, and some functions and tables are taken from it.
- **[ChimeraX](https://www.cgl.ucsf.edu/chimerax/)** (UCSF RBVI) — the example
  for volumes, surfaces and lighting. Some commands have its names and
  definitions; no code is taken from it.
- **[VMD](https://www.ks.uiuc.edu/Research/vmd/)** — the DCD reader follows its
  molfile plugin.
- **[PyDSSP](https://github.com/ShintaroMinami/PyDSSP)** (MIT) — secondary
  structure.
- **[Vaa3D](https://github.com/Vaa3D)** — the example for volume microscopy: the
  three linked slices and the SWC and `.v3draw` formats. No code is taken from it.

### Interface

The in-viewport interface is drawn by **[emtk](https://github.com/tpeulen/emtk)**
(MIT), a pure-Python immediate-mode toolkit that grew inside chimol and is now
its own project — which is what lets the browser build have an interface at all,
since it has nothing to compile. emtk is itself a re-implementation of Dear
ImGui, and it carries its own `CREDITS.md` naming what it was ported from
(Dear ImGui, ImGuiColorTextEdit, imgui_club, pyCirclize) with the upstream
licence texts beside it. Porting another ImGui widget is documented there, not
here: the scaffolder moved out with the code.

### Licence

chimol is MIT (see `LICENSE`). `NOTICE` has the copyright notices of the parts
that come from other programs, all under permissive licences. The spectra in the dye
library are data of [FPbase](https://www.fpbase.org) under CC BY-SA 4.0.
