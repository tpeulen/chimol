# Working in chimol

chimol is the independent viewer package (one Python engine + WGSL shaders)
that ChiSurf consumes. Dependency direction is one-way: **chisurf imports
chimol, chimol never imports chisurf.** The chisurf-side plugin wrapper and
its tests live in the chisurf checkout at `chisurf/plugins/chimol/` —
notably `test/toolkit_free.py`, the subprocess probe harness, and
`test/test_browser_chain.py`.

## The tree, and what may import what

```
chimol/
  core/       the object model and its services (viewer.py, objects, selection/, colors,
              camera, volume, settings/, undo, session, playback, events, representations)
  render/     the GPU: scene contract, packing, the WebGPU backend, pipelines registry,
              compute, ray tracer, gpu/{native,browser}, wgsl/
  ui/     the in-viewport UI drawn with emtk: gui.py (window framework), menus, panels/,
              keybindings, wizards, tours, data/*.json
  viewport/   canvas.py -- host events -> chrome -> picking -> camera (toolkit-free)
  commands/   the command language: registry (@command, CommandGroup), parser, dispatch,
              the built-in groups; Cmd = compose(DEFAULT_GROUPS)
  io/         readers, writers, fetch; registry.py (formats + fetch sources)
  plugins/    api.py (PluginAPI) + the in-tree plugins: labelling mutagenesis
              density hierarchy history dbg symmetry scores demos
  hosts/      the surfaces -- native/ (rendercanvas), web/ (Pyodide), notebook/ -- and base.py
  agent/      chimol for programs: Session (structured results, offscreen render), protocol,
              `chimol run/commands/describe/mcp`, the window bridge (`agent on`) -- docs/agents.md
  geometry/ analysis/ data/ testing/

A feature lives in **one** directory. `analysis/` is what a structure *is*
(hydrogen bonds, clashes, secondary structure, surface area) -- asked by
anything, owned by nobody. A feature with a wizard, a command, a library and a
panel is a plugin, and all four go in its folder: mutagenesis was the rotamer
machinery in `analysis/`, an 865-line library beside it, its wizard's state in
`ui/wizards/base.py`, its runner in `ui/wizards/`, and its command in
`commands/builtin/interactions.py` -- five directories for one feature and no
directory that held it.
tools/        not shipped: deps.py (layering check), check_imports.py ...
```

The widget library `emtk` is **its own project** (https://github.com/tpeulen/emtk, MIT, pure
Python, no dependencies), imported as a third-party package. It knows nothing
of chimol: if a widget needs to know a verb, a keyword or a file suffix, chimol
passes it in. It is packed into the browser zip like any dependency, and it has
its own suite -- a change to a widget is proved there first.

`tools/deps.py --check` enforces the layering (`LAYERS` there; the baseline
of known violations may only shrink) and forbids new import cycles. **No**
chimol module imports wgpu -- the GPU is reached through emtk's seam
(`from emtk.gpu import api as wgpu`; `emtk.gpu.native` on the desktop,
`emtk.gpu.browser` in a page). `python tools/check_imports.py` imports every
module; none may fail.

## Plugins

Everything a plugin can add goes through `chimol.plugins.api.PluginAPI`, and
the in-tree plugins under `chimol/plugins/` use nothing else -- that is the
proof the API is enough. A plugin is an object with `name` and
`register(api)` (or a `Plugin` class, or a bare `register(api)` function). It is found **drop-in** -- a folder or `.py` in `~/.chimol/plugins`, in `CHIMOL_PLUGIN_DIRS`, or copied into `chimol/plugins/` (no install; `plugins`, `plugins dir`, `plugins reload` at the prompt) -- in-tree via `plugins/__init__.py::BUILTIN`, or through the `chimol.plugins` entry-point group. `Cmd.__init__` calls
`load_plugins(cmd)`; `CHIMOL_PLUGINS=none|a,b` narrows the set; a
`register` that raises is logged and rolled back, never fatal.

| `api.` | what it adds | registry |
|---|---|---|
| `add_command(fn)` / `add_group(CommandGroup)` | commands, `cmd.<name>` reachable | `commands.registry` (owner-tagged, first owner keeps a name) |
| `add_menu(menu, rows)` / `add_menu_generator(name, fn)` | rows on the bar (`menu_bar()`); a generated section spliced by `{"generate": name}` | `chrome.menus.contribute/register_generator` |
| `add_wizard(name, WizardSubclass)` | `wizard <name>` starts it; hooks `start/action/finish/on_pick` | `chrome.wizards.WIZARDS` |
| `add_panel(key, factory)` / `open_panel(key)` | an in-viewport window, opened the one way | `chrome.panels.PANELS` (keepalive in `gui.panels[key]`) |
| `add_representation(RepresentationSpec)` | `show/hide/as <name>` builds it after the built-ins | `core.representations.REPRESENTATIONS` |
| `add_pipeline(PipelineSpec)` | a shader + vertex layout + draw rule for a geometry kind | `render.pipelines.PIPELINES` |
| `add_format(FormatSpec)` / `add_fetch_source(FetchSource)` | `load` routes by kind, a reader for a suffix, a database for `fetch` | `io.registry.FORMATS/FETCH` |
| `add_setting(name, path=, kind=, default=)` | a `set`/`get`/`unset` setting | `core.settings.registry` |
| `add_keybinding(action, key, command)` | a key that runs a command line | `chrome.keybindings` |
| `on(topic, fn)` | `objects.changed`, `selection.changed`, `frame.changed`, `command.executed` | `viewer.bus` (`core.events.EventBus`) |

`api.host` is the host (`hosts/base.py::HostServices`: `load_structure_from_path`, `refresh_objects`, `set_object_visible`, `select_object`, `run_demo`, fullscreen…). `api.unload()` reverses every registration under the plugin's owner tag. `examples/chimol_stars_plugin/` is a complete out-of-tree plugin to copy (`test_example_plugin.py` keeps it working).
Commands and plugins use the viewer's **public** face, declared in `core/api.py::ViewerAPI` (kept in step with the callers by `test_viewer_api_is_the_face.py`) -- `viewer.objects`,
`update_view()`, `gui`, `renderer`, `playback`, `measurements`,
`activate_object()`, `rep_state()` -- and `test_no_private_viewer_reach.py`
keeps the remaining `viewer._x` reaches to a listed, shrinking set.

## Every display string is translated (de, fr)

chimol has no translation machinery of its own: it is the **`chimol`
domain of `emtk.i18n`** (`chimol/i18n.py` is a `tr` partial and the catalogue
registration, nothing more). The host picks the language -- ChiSurf sets it,
the standalone viewer takes `--lang`, else `EMTK_LANG`, else the OS locale.

- Wrap display text where it is **shown**: `tr("Load a structure")`,
  `tr("Loaded {path}").format(path=p)` -- translate first, format after.
  Text defined before a language exists (a module-level label table) is
  `mark()`-ed where defined and `tr()`-ed where painted; layout widths use the
  translated string.
- Never translate an identity: menu/window keys, command lines, setting
  names, object names. **PyMOL command names and their arguments stay
  English** (they are a language); their `help` summary (the first docstring
  line of an `@command`) is translated.
- After changing text: `python tools/i18n_extract.py` (one call to
  `emtk.i18n.extract`, declaring chimol's JSON data files and the `@command`
  summaries), translate the new `unfinished` entries in
  `chimol/locales/chimol_{de,fr}.ts`. `tests/test_i18n.py` fails on an
  untranslated literal at a display sink, a missing or untranslated
  catalogue entry, or a broken `{placeholder}`.

## No GUI toolkit

**ChiMOL has no Qt; do not add any** -- not as host, painter, test helper or
tool. `tests/test_viewer_is_toolkit_free.py` and `tools/check_imports.py` check
it.

- The in-viewport chrome (panel, menus, command line, sequence strip) is drawn
  by the engine itself: one rendering path for every host. `core/toolkit.py`
  holds the viewer's base class, signals and timer.
- Anything richer that *embeds* the viewer (editors, docks, toolbars beyond
  the window) lives on the **host side**, e.g. the chisurf plugin
  (`chisurf/plugins/chimol/`, an emtk surface).
- **Verification** drives the desktop host offscreen, the subprocess probe or
  the actual page.

## One code path

There is exactly one implementation of the viewer, the panel, the mouse
modes and the commands. The hosts — the desktop window (rendercanvas),
ChiSurf's emtk surface, the notebook and the browser page — differ only in
where pixels go and where events come from:

    DOM events → emtk/web/boot.js → emtk.web.page.WebPage
                 (emtk.events.button_from_dom / buttons_from_dom,
                  emtk.keys.key_from_dom, the wheel's sign)
                 → hosts/web/page.py Page (an emtk.app.Surface)
                 → viewport/canvas.py on_pointer_press/move/release

    canvas events → emtk.native.CanvasEvents → hosts/native/canvas.py
                 CanvasView → the same on_pointer_press/move/release

The page itself -- Pyodide boot, archive, DOM forwarding, drop/mount,
rAF loop -- is **emtk's** (`emtk/web/`), shared with every emtk app;
chimol supplies only its surface (`hosts/web/page.py:make_app`) and its
bundle (`hosts/web/serve.py`).

Never add a browser-only command set, a browser-only scene builder, or any
JavaScript that draws. emtk's `boot.js` is a loader and an event forwarder; a
guard test (emtk `tests/test_web_serve.py`) fails if it ever contains `createRenderPipeline`, `createBuffer`
or `beginRenderPass`. A `hosts/web/commands.py` with its own `bg_color`/`turn`/
`select` was written once and rejected on sight — do not re-create it.

## A window is cached on what its body draws -- never on a counter alone

The chrome keeps last frame's vertices per block: the furniture under the
windows, one block per floating window, the furniture over them. A block
is re-emitted when its key moves, and a window's key is its frame
(position, size, collapsed, title) plus **what its body draws**.

That last part is the whole rule, and it used to be a counter --
`body_revision`, bumped by whoever changed the body. A counter is only as
good as the writers that remember, and the writer that forgets produces
no error, no warning and no missing pixel: it produces a correct picture
of an older moment, which reads as "the buttons do not work". The Mouse
panel read `State 1 / 464` through a whole trajectory, because the frame
number, the stride and the mouse mode are written by the playback loop --
code that has never heard of that window.

So, in order of preference:

- **Say nothing, and be keyed on `chrome_fingerprint`.** The default. A
  `GuiWindow` with no `body_key` is keyed on everything the chrome draws
  from, which is what a window compared before windows had blocks of
  their own, and is still cached through camera motion -- the only time
  anyone is watching the frame rate. Measured at 0.12 ms/frame for the
  whole chrome with two floating windows and the nerd overlay ticking.
- **Declare `body_key`** (`() -> object`, `emtk.redraw`) when the body
  draws something the fingerprint has never heard of, or when it is
  heavy enough to want tighter caching. It is computed every frame, so
  keep it to the numbers and flags the drawing reads.
- **Bump `body_revision`** only where the body *owns* what it changed --
  a list it scrolled, a field it typed into -- next to the mutation. The
  framework already does it for routed input (`_press_window` /
  `_drag_window` / `wheel_window` / the focused-key route).

`emtk.redraw` is where this lives: `content_key`, `changed`, `always()`
for a body that will not say, and `BlockCache` for the host side.

Never assert a panel works from its model state: assert the **quad
array** changed (`renderer._chrome_quads()` identity) or the rendered
pixels. Model-level tests pass through every frozen-cache bug there has
ever been -- including this one, which passed every model-level test it
had.

## Colours, corners and faces are the theme's, looked up while drawing

The interface has the look of emtk's theme (`emtk.theme`), and the theme can
change while the window is open. So nothing in `ui/` or `plugins/` keeps a
colour: `tests/test_interface_theme.py` searches the sources for colours in
constants, imported by name or written in numbers.

- **`ui/palette.py`** names a colour by what it is for and says which colour of
  `emtk.style` that is. Write `palette.PANEL_BG` or `style.TEXT` in the drawing
  code. A new pair of text and ground goes into `READABLE_PAIRS`; the test asks
  for a contrast of 4.5 in every theme.
- **`ui/parts.py`** draws the buttons, tabs, fields, tick boxes, sliders and
  scroll bars. Use it, so that a button looks the same in every panel; boxes of
  your own take their corners from `emtk.boxes`.
- **`ui/text.py`** measures text. The interface face has letters of different
  widths: lay labels out with `text_width`. What stands in columns is drawn
  inside `with code_face(p):` and may be counted in `char_width`.
- **`ui/theme.py`** applies the theme. The hosts call `start()` before the first
  layout, the setting `internal_gui_theme` is followed with every frame, and a
  program around ChiMOL that has applied a theme goes before both. `look_key()`
  is part of the key of every kept block.
- **The molecule's colours are not the theme's**: residues, chains, dyes, the
  pink of a selection. Text in such a colour goes through `palette.readable`.
  Such a constant is entered, with its reason, in `KEPT` of the test.
- Pictures (`render/figure.py`, ray images, movies) know no theme. A theme must
  never change a pixel of them.

## The browser host handles events; it does not refresh the panel

`hosts/web/page.py`'s `on_pointer_press/move/release`, `on_wheel` and
`on_key_press` (emtk has already translated the DOM event) make one engine
call each and return whether a frame is due. Nothing else. A
`release` that also rebuilt the object list ("so the strip follows the
pick") closed every menu the press had just opened -- `set_rows`
dismisses menus -- so the page's menu bar, `A/S/H/L/C` buttons and
right-click menu all opened and closed within one click, and no probe saw
it because the desktop hosts never did that (round 23). Two rules:

- Panel refreshes are driven by the **object list's revision**
  (`consume_object_changes`) on every host, and by nothing else.
- Cross-cutting state the chrome mirrors (the viewer's selection into the
  sequence strip) is wired **once, in `hosts/base.py`**
  (`connect_sequence_mirror`), and each host calls it. A host that reaches
  for `sync_panel` from an event handler is re-creating this bug.

## Verify by executing the layer that changed

A source read is not a verification. Round 16's browser-chain tests passed
while the browser was broken, because the DOM's *delivery order* was only
audited, never replayed: the DOM delivers `dblclick` as an **extra** press
with **no trailing release**, where a desktop window delivers `press, release,
dblclick, release`. That one difference wedged the panel. Rules:

- Replay each host's **exact** event sequence — including clicks that
  precede the gesture under test. A pristine gesture passing proves
  nothing about a page where users double-click menus first.
- Use the subprocess probe for engine/abstraction behaviour; run the page
  itself for boot.js/`demo.py` behaviour. Never accept a pass on the desktop as
  evidence about the browser.
  The page runs headless under Playwright (`test_browser_menus.py`,
  `test_browser_render.py` in the chisurf test dir): Chromium with
  `--enable-unsafe-webgpu` boots Pyodide and draws in about a minute, and
  `page.mouse.click`/`dblclick` deliver the DOM's real event order. Read
  the page's state through `globalThis.emtkApp` (the `Page` surface) and
  `globalThis.emtkPage` (emtk's `WebPage`: `draw()`, `key(...)`; Pyodide proxies:
  `.length`/`.get(i)` on lists, `.get(key)` on dicts).
- The zip is a **build artifact**: after any Python change, rebuild it
  (`python -m chimol.hosts.web.serve --build-only`) before touching the page.
  The server sends `Cache-Control: no-store`, but it can only serve the
  zip that exists on disk — a stale zip runs old code and no header fixes
  that.

## Browser page workflow

```bash
python -m chimol.hosts.web.serve --build-only         # rebuild the site (~/.cache/emtk-web/chimol)
python -m chimol.hosts.web.serve --no-open            # serve the page
python -m chimol.hosts.web.serve --pyodide <dir> --isolate --no-open   # local Pyodide
# = python -m emtk.web.serve with chimol's bundle; every emtk.web.serve option works
```

The page runs **every** shipped demo and tour, and that is a test
(`test_browser_demos.py` in the chisurf test dir), so the zip must carry
what they need:

- `chimol/data/demos/` is the demos' own material and ships whole: the
  PDBs and the **frozen biofilm** `biofilm_growth.rmf.npz`
  (`io/rmf_snapshot.py`) for hosts with no RMF library and no simulator,
  and the **frozen NPC** `npc_integrative.frozen.npz` (`plugins/smlm/frozen.py`,
  1.8 MB: six uint8 maps, the scaffold as prototype + operators) for hosts
  without IMP.bff or a route to the sources -- thawed into the demo cache
  when a builder raises `DemoDataUnavailable`. A large file committed on
  purpose is named and capped in `tools/data_registry.py::SHIPPED_LARGE`.
  A demo that names a new small file puts it there.
- **The page is self-contained; it never downloads a demo's material.**
  Bulk files (>= 512 KB) are not committed: they are recorded in
  `chimol/data/registry.json` and the desktop fetches them on first use
  (`plugins/demos/fetch.py`). The packer (`hosts/web/serve.py::registry_demo_files`)
  puts every registry file a shipped `.cml` names into the zip at
  `chimol/data/demos/<name>` -- today the trajectory `hgbp1_transition.dcd`
  (3.6 MB) and the tomogram `cryoet.tomo.pto` (19 MB) -- taken from the
  checkout or the demo cache and checked against the recorded sha256. A
  missing or mismatching file **stops the build** (`MissingDemoData`); run
  `python tools/data_registry.py --fetch` first. Never make the page reach
  the download host.
- The bundle ships pure-Python dependencies the engine imports lazily and
  Pyodide does not ship (`PURE_PYTHON_DEPENDENCIES` in `hosts/web/serve.py`;
  today `ihm`, for `fetch PDBDEV_...`). PyPI has `ihm` as an sdist only, so
  it cannot come from `micropip`; the packer takes it from the environment
  that packs.
- Downloads in a page go through `io/net.py::_download_in_page`, a
  synchronous XHR read as `x-user-defined` text and masked back to bytes.
  `pyodide.http.open_url` is **text** and corrupts anything binary (a
  gzipped map, a BinaryCIF) -- do not go back to it.
- Only `hosts/**` may hold code a browser cannot import.
- **GPU readback in a page is only possible on a suspendable stack.**
  WebGPU maps buffers asynchronously and nothing else; the engine is
  synchronous. emtk's `boot.js` therefore enters Python through
  `PyProxy.callPromising` (JSPI) for every event that can *run a command*
  (press, release, Return, a drop), and `emtk/gpu/browser.py::_Queue.read_buffer`
  waits with `pyodide.ffi.run_sync`. `ray`, `png` from the tracer, and
  every compute readback depend on it; a plain call raises with the cure
  named. Page tests that run such commands use
  `emtkApp.cmd.do.callPromising(c)` or the real key path.
- **Eight storage buffers per compute stage** is WebGPU's baseline (Chrome
  on Metal gives 10). The ray tracer's prelude binds four
  (`spheres`, `tri_verts`, `node_bounds` -- both box corners interleaved
  -- `node_meta`, `prim_index`) plus a uniform, and `raytrace.wgsl` four
  more (`colors` -- spheres then triangles, `w = alpha + 2*group` --
  `tri_normal`, `lights`, `pixels`). Adding a buffer breaks the page
  silently: an invalid pipeline traces black and only warns in the console.
- Index arrays that feed `reduceat`/fancy assignment must be `np.intp`,
  not `int64`: wasm32 NumPy refuses int64 indices ("cannot cast int64 to
  int32 (safe)"). `render/bvh.py` learned this from `ray`.

Local files reach the engine as **paths on Pyodide's filesystem** and no
other way: a drop on the canvas writes under `/mnt/dropped`, the "Mount
folder…" button mounts a directory handle at `/mnt/local`
(`pyodide.mountNativeFS`; Chrome's File System Access API), and both are
then ordinary directories for `load` and the in-viewport file dialog
(`Page.user_files_dir` picks where the dialog opens). emtk's `boot.js`
writes bytes and calls `emtkPage.open_path`; it never looks inside a file.

## Bugs

A bug is closed by a regression test that replays the failing sequence.

`PRD-128` and the like in comments are numbers of internal design notes. All of them are
closed. What they left as it is, and why:

- **Cartoon of a very large assembly** (3J9M, 237 000 atoms) takes 0.4 s to build, 2.2 times faster
  than before the note; the target of three times was not reached. The time is spent once per change.
- **Ten million atoms** (64 ribosomes) take 0.2 s for a frame in full detail. While the view moves,
  the level of detail keeps the frame rate at the screen's; the detail comes back at rest.
- **The first start on a computer** compiles about 50 render pipelines, over a second. The window says
  so; there is no bar, because the driver does not report progress.
- **Neuron and microscopy files** (`.swc`, `.v3draw`, OME-TIFF, IMOD `.mod`) are tested with files the
  tests write themselves, not with files of the programs that make them.
- **Zarr, Imaris and raw tilt series** are not read; convert them to MRC, HDF5 or OME-TIFF.
