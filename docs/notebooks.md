# Embedding Chimol in notebooks and web pages

`NotebookViewer` turns the existing Chimol browser host into notebook output.
It uses IPython's [rich HTML display protocol](https://ipython.readthedocs.io/en/stable/config/integrating.html#rich-display),
so there is no widget extension to install and no local server to keep running.
The kernel prepares files and startup commands; the browser runs the full
Chimol engine. Outputs share a Pyodide runtime in the notebook page by default.

## Display a structure

```python
from chimol import NotebookViewer

view = NotebookViewer("protein.pdb", commands="as cartoon", height=600)
view.do("color chain")
view  # last expression in the cell, or display(view)
```

Use a WebGPU-capable browser with the notebook served over HTTPS or localhost.
Rerun the cell or trust the notebook when reopening saved output: JupyterLab
removes iframes from untrusted output. The first display downloads Pyodide,
NumPy and Pillow and starts the engine, so it takes longer than a normal plot.
The kernel does not need wgpu, a window or ipywidgets. The packer needs the existing
browser bundle dependency `ihm`; install it with `pip install ihm` if needed.

Notebook viewers use a white background by default. To choose another color,
add a normal startup command, for example `view.do("bg_color black")` before
displaying it. The same background is used for raster and ray-traced images.

## Minimal viewer

```python
view = NotebookViewer("protein.pdb", commands="as cartoon", minimal=True)
view
```

This gives the molecule the full canvas: no menus, toolbar, sequence strip,
object list, mouse panel, info panel, command line or status bar. Rotation,
zoom and picking use the usual engine handlers. Loading another structure
keeps the view minimal.

To keep just the command line alongside the molecule:

```python
view = NotebookViewer("protein.pdb", minimal=True, command_line=True)
view
```

Click the canvas and press Return to type. `minimal=False` retains the full
interface. `command_line=False` also works independently in the full interface.

## Faster startup

Notebook output now omits the bundled demos and tours by default. The viewer,
shaders, formats, commands and plugins still use the same browser engine.
The Demo menu is omitted when its material is absent. To include it:

```python
view = NotebookViewer("protein.pdb", include_demos=True)
```

For the bundled T4 lysozyme sample, output shrank from about **28 MB to 4.7 MB**.
On local Chromium runs with cached runtime downloads, a minimal viewer became
interactive in roughly **3.1 seconds**, compared with **4.0 seconds** previously.
Building the output in Python fell from roughly **1.8 seconds to 0.4 seconds**.
These are measurements on one machine; first-use downloads and larger inputs
can take longer.

Pyodide, NumPy, Pillow and the GPU backend now initialize once per notebook
page. Later outputs reuse them while retaining separate molecules, cameras,
selections, settings and plugin registries. Removing or rerunning the first
viewer cell leaves the shared runtime available for the remaining outputs.
In a local Chromium check, a subsequent viewer became interactive in roughly
**2 seconds**. Loading structures and constructing each viewer still take time.

The runtime lasts until the notebook page is reloaded. Different Pyodide URLs
or changed engine builds use separate runtimes, so updated sources do not
silently reuse old imports. Independent runtimes remain available:

```python
view = NotebookViewer("protein.pdb", shared_runtime=False)
```

Sharing uses emtk's runtime-provider hook. Older emtk loaders and hosts that
block access to the embedding parent fall back to independent startup.
Opening exported HTML as a standalone page also starts its own runtime.
An unchanged viewer reuses its built HTML. Browser download caching and a
locally hosted `pyodide_url` can further reduce first-use download time.

## Files, data and database entries

```python
view = NotebookViewer(height=500, width="100%")
view.load("protein.cif", name="protein")
view.load("density.mrc", name="density")
view.do("as cartoon, protein")
view
```

Files are read when `load` is called and keep their original suffix, so the
normal format registry handles them. They are placed on the browser's
in-memory filesystem before the normal `load` command runs. Paths containing
spaces and commas are preserved. The browser never reads the kernel's disk.
Formats that require an unavailable compiled library retain the browser
host's existing limitations.

```python
pdb_text = open("protein.pdb").read()
view = NotebookViewer().load(data=pdb_text, format="pdb", name="protein")
view.do("as spheres; bg_color white")
view
```

`data` accepts text or bytes; use bytes for binary formats, for example
`load(data=map_bytes, format="mrc")`. Supply exactly one of `path` and `data`.
Multiple loads and commands run in the order they were added.

```python
view = NotebookViewer().fetch("1crn", name="crambin")
view.do("as cartoon; color chain")
view
```

`fetch` uses Chimol's existing PDB/EMDB/AlphaFold sources in the browser.
Remote sources must be reachable from that browser and allow its requests.

## Interaction and subsequent Python cells

Each display has independent objects, camera, selection and command state,
including when it shares the underlying Pyodide runtime.
Click the canvas to focus it, then use the usual mouse gestures and available
controls. With command entry enabled, Return opens the prompt. GPU readback commands run through the same
suspendable call path as the browser host.

Python methods configure the next display. They do not send live commands to
an existing output. To show another configured snapshot:

```python
view.do("select active_site, resi 20-40; color red, active_site")
display(view)
```

Interactions made inside an output do not modify the Python object. Export
also uses the files and commands queued in Python, rather than capturing
changes made interactively in a previous output.

## Embed in another web page

```python
html = view.to_html()                 # complete document
view.save_html("chimol-viewer.html")
```

Serve the document on HTTPS or localhost. The app archive, shaders, UI assets
and input bytes are inline; Pyodide and its packages load from
the CDN. To use your own Pyodide distribution, pass the absolute URL of its
`pyodide.js` as `pyodide_url`.

```html
<iframe src="chimol-viewer.html" title="Molecular viewer"
        style="width:100%;height:600px;border:0" allowfullscreen></iframe>
```

The app is bundled for every independent output. Expect roughly 4.7 MB before
adding your own input files, or 28 MB with `include_demos=True`; clear redundant
outputs before sharing a notebook. `to_html()` caches
an unchanged Python snapshot, and queuing another file or command rebuilds
from the current sources. No stale development-server zip is reused.

## Verification

```bash
python -m pytest -q tests/test_notebook.py
CHIMOL_TEST_BROWSER=1 python -m pytest -q tests/test_notebook_browser.py
CHIMOL_TEST_BROWSER=1 python -m pytest -q tests/test_notebook_shared_browser.py
```

The browser test boots the complete bundle inside an iframe, checks molecular
pixels, clicks the canvas, types through real DOM keyboard events and checks
the resulting pixels. It covers the full interface, minimal mode and minimal
mode with command entry, including GPU readback. It needs Playwright with
Chromium and WebGPU support.

The shared-runtime test creates two outputs concurrently and confirms one
interpreter initialization. It checks isolated settings and colors, input
while another viewer performs GPU readback, and continued operation after
removing the first output. Mounted files remain intact during disposal.
