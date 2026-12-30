---
name: chimol
description: Drive the chimol molecular viewer -- load structures (PDB/mmCIF/maps/trajectories), select, style, measure, render figures (PNG, ray-traced, orbit movies) and write files (PDB/CIF/XYZ, glTF/OBJ/PLY/STL meshes, sessions). Use for any molecular-structure visualisation or figure task when the chimol MCP tools (chimol_run, chimol_render, ...) or the `chimol` CLI are available.
---

# chimol

chimol is a molecular viewer with a PyMOL-style command language (~240 commands).
Everything is a command line; you drive it through one of:

| you have | how |
|---|---|
| MCP tools `chimol_*` | `chimol_run {script}`, `chimol_render {...}`, `chimol_state`, `chimol_commands {filter}`, `chimol_describe {name}`, `chimol_status` |
| a shell | `chimol run <files/ids/scripts> -e "<cmds>" [--png out.png --size WxH] [--json]` (or `python -m chimol run ...`) |
| Python | `from chimol.agent import Session` -- see below |

Python, the same operations as the MCP tools:

```python
from chimol.agent import Session
s = Session(size=(1024, 768))      # headless viewer with a GPU renderer; Session(gpu=False): no rendering, faster
r = s.run("load /abs/x.pdb\ncount_atoms name CA")   # -> Result
r.ok, r.errors, r.messages, r.files                  # bool, [str], [str], [abs paths written]
r.values                            # [{"command": "count_atoms", "value": 165}];  r.value = the last one
s.state()                           # = chimol_state: objects, selections, view, cwd
s.render("/abs/fig.png", 1600, 1200, ray=False)      # numpy image; also writes the PNG
s.commands("surface"); s.describe("png")             # = chimol_commands / chimol_describe
```

Not set up yet? `claude mcp add chimol -- chimol mcp` (needs the `chimol` package).

## The loop

1. **Look before acting.** `chimol_state` (`s.state()`; `chimol run --json` includes it)
   lists objects (name, atom count, source), named selections and the view. Use those names.
2. **Find the command.** Unsure of a name or its arguments: `chimol_commands {"filter": "surface"}`,
   then `chimol_describe {"name": "..."}`. Do not guess argument order.
3. **Run.** `chimol_run {"script": "line1\nline2"}` (or `;`-separated). Read the result:
   `ok`, `errors` (with "Did you mean" hints), `messages`, `values` (what computing
   commands returned), `files` (what was written).
4. **Verify visually.** After any visual change, `chimol_render` and look at the image. A
   command can succeed and still not look right (wrong selection, object off-screen,
   everything hidden). `orient` or `zoom` if the molecule is not framed.
5. **Deliver files with absolute paths** and report the paths from `files`.

`chimol_status` says whether you are driving the user's open window (`bridged: true`; they
see every change) or a headless viewer. In a bridged window, do not `delete all` or
`reinitialize` without being asked -- that is the user's work.

## Loading

```
load /abs/path/model.pdb            # .pdb .cif .bcif .xyz .rmf; maps .mrc .map .ccp4 .tif .nrrd; sessions .cms
load /abs/path/model.pdb, name      # object name
fetch 1crn                          # PDB; also EMD-3061 (map), AlphaFold, PDB-IHM ids (network)
load_traj /abs/traj.dcd, name       # frames onto an existing object
session_load /abs/s.cms
```

## Selections (PyMOL algebra)

`all`, `polymer`, `polymer.protein`, `solvent`, `organic`, `hetatm`, `hydro`, `backbone`,
`sidechain`, `metals`, `visible`, `name CA`, `elem C`, `resn ALA+GLY`, `resi 10-20`,
`chain A`, `ss H` (helix) / `ss S` (strand) / `ss L+''` (loop), `b > 50`,
`objname and ...`, `and` / `or` / `not` / parentheses,
`resi 10 around 5` (atoms within 5 A, **excluding** resi 10), `resi 10 expand 5` (within
5 A, **including** it), `all within 5 of resi 10` (same as expand), `byres (...)`,
`bychain (...)`, `first ...`, `last ...`.

A binding site *with* its centre: `byres (resi 26 expand 6)`. Without: `byres (resi 26 around 6)`.
**Parenthesise what `byres`/`bychain` apply to**: `byres all within 6 of resi 26` means
`(byres all) within 6 of ...` (PyMOL's precedence too), not the whole residues.

Name selections: `select site, byres (resn LIG around 5)`, then use `site`. Named
selections are saved in sessions; their highlight markers show in the window but are
not drawn into `png`/`ray`/`render` output.
**Not supported:** slash macros (`/obj//A/10/CA`, `A/10/`), a bare `within` with
nothing on its left, `nucleic`. Check a selection with `count_atoms <sel>` (its value is
returned); 0 atoms means the selection is wrong, not the structure.

## Representations

`show <rep>[, sel]`, `hide <rep>[, sel]`, `as <rep>[, sel]` (show only this one), `hide everything`.
Representations: `cartoon` (`ribbon`), `trace`/`ca_trace`, `lines`, `sticks`, `licorice`,
`spheres` (`atoms`), `nb_spheres`, `dots`, `surface`, `mesh`, `metaballs`, `labels`,
`ellipsoids`, `plane`.

```
as cartoon
show sticks, resn LIG or (byres (resn LIG around 5) and not name N+C+O)
hide everything, solvent
set sphere_scale, 0.3
transparency 50, all, cartoon      # percent, selection, target (surface|cartoon|atoms|all)
```

## Colour

```
color ss                 # secondary structure;  also: by_chain, by_element (cpk), by_residue, spectrum, single
color red, chain A       # named colours: red green blue yellow orange cyan magenta white grey80 ...
color #ff8800, resi 10-20   # hex as #rrggbb (NOT 0x...)
util.cbc                 # one colour per chain
spectrum b, blue_white_red          # by property: b, q, resi, count, index, partial_charge
spectrum count, rainbow, name CA
set_color mine, [0.2, 0.4, 0.9]    # or #3366ff; then: color mine, chain A
bg_color white
```

## Camera

`orient [sel]`, `zoom sel[, buffer]`, `center sel`, `turn y, 45` (x/y/z, degrees),
`move z, -10`, `get_view` (returns 18 numbers) / `set_view (...)`,
`scene name, store` / `scene name` (recall view + colours + reps), `view key, store`.

## Measure and query (values come back in `values`)

```
count_atoms name CA                 # -> 165
get_names / get_chains / get_title obj
get_extent sel                      # -> [[xmin,ymin,zmin],[xmax,ymax,zmax]]
get_area sel                        # A^2 of sel in context (vdW; set dot_solvent, on for SASA)
distance d1, sel1, sel2             # also mode=2 for polar contacts
iterate name CA and resi 1-5, print(resn, resi)   # printed lines arrive in messages
intra_rms obj / rms_cur a, b / align a, b
label resi 26 and name CA, "%s%s" % (resn, resi)  # an expression, not a template
```

## Rendering and figures

| want | do |
|---|---|
| look at the current view | `chimol_render {}` (returns the image) |
| figure file | `png /abs/fig.png, 2400, 1800` (supersampled; `dpi=300` sets print size; `transparent=1`) or `chimol_render {"path": "/abs/fig.png", "width": 2400, "height": 1800}` |
| ray-traced (shadows) | `png /abs/fig.png, 1600, 1200, ray=1` or `ray /abs/r.png, 1600, 1200, ao=16` (ambient occlusion), `chimol_render {"ray": true}` |
| one dimension | `png /abs/fig.png, width=1200` keeps the window's aspect |
| orbit movie | `movie /abs/orbit.gif, 36` (36 PNG frames + animated GIF) |
| stereo / panorama | `camera sbs` (or `tb`, `anaglyph`) then `png ...`; `camera mono` to return; `png ..., camera=360` |
| annotations | `scalebar 20`, `key red:low white: blue:high`, `arrow2d ...` |

Large images are tiled automatically past the GPU texture limit. Headless sessions render
with the same renderer as the window.

## Writing files (format follows the extension)

| extension | writes | note |
|---|---|---|
| `.pdb` `.ent` `.pqr` | PDB | `save /abs/out.pdb, sel` writes only `sel`, coordinates as currently moved; secondary structure as HELIX/SHEET |
| `.cif` `.mmcif` | mmCIF | secondary structure as `_struct_conf`/`_struct_sheet_range` |
| `.xyz` | XYZ | element + coordinates |
| `.glb` `.gltf` | glTF 2.0 mesh of what is drawn | PowerPoint Insert > 3D Models, Blender, web |
| `.obj` `.ply` | coloured triangle mesh | Blender, MeshLab |
| `.stl` | triangles, no colour | 3-D printing |
| `.wrl` `.vrml` | VRML 2.0, coloured | |
| `.png` | image | same as `png` |
| `.pse` `.cms` `.chimol` | chimol session | `session_save`; PyMOL cannot read it |

The secondary structure written is what the object holds (the file's, or `dss`'s; `alter sel, ss='H'` edits it, `iterate sel, print(resi, ss)` reads it) and `load` reads it back.
`.sdf`, `.mol2`, `.gro`, ... have **no writer**: `save` reports an error -- use `.pdb`/`.cif`.
A mesh export writes what is *shown*: set representations first.

## Scripts and batch

A `.cml`/`.pml` file is one command per line (`#` comments); run it with `@/abs/script.cml`
or `chimol run script.cml`. `chimol run ... --json` prints `{ok, steps, png, state}`; exit
code 0 ok, 1 a command failed (stops there unless `--keep-going`), 2 bad usage.

## Pitfalls

- Relative paths resolve against the server's working directory (`chimol_state` -> `cwd`),
  which is rarely what you mean. Use absolute paths.
- Commas separate arguments; quote paths containing commas or spaces: `save "/a b/x.pdb"`.
- `fetch` needs network; prefer local files when given.
- An unknown command or setting is an error with suggestions -- read `errors`, then
  `chimol_commands` rather than retrying variants.
- Many PyMOL settings exist (`set name, value`), but not all: e.g. `cartoon_transparency`
  and `ray_shadows` do not; use `transparency 50, all, cartoon` and `ray ..., ao=16`.
  `.gro`/`.sdf`/`.mol2` cannot be loaded or saved.
- Secondary structure is assigned on load (from HELIX/SHEET records, else computed), so
  `ss H` and `color ss` work immediately; `dss` re-assigns it after you edit coordinates.
- `chimol run --json`: chimol logs warnings to **stderr**; read stdout alone (do not `2>&1`)
  or the JSON will not parse.
- `get_area sel` is the area of `sel` **in context** -- every atom of the object occludes
  (a residue's exposed area in the protein, not in isolation). `set dot_solvent, on` for SASA.
