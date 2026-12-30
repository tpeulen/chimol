# Driving chimol from programs and agents

Everything chimol does is a command line, so everything it does can be driven
from outside: from Python, from a shell script or CI job, and from an AI agent
over the Model Context Protocol. All three go through one layer,
`chimol.agent`, and get the same thing back: structured results, not a log to
parse.

| you are | use | you get |
|---|---|---|
| Python code | `chimol.agent.Session` | `Result(ok, messages, errors, values)`, `render()` → array/PNG, `state()` → dict |
| a shell script / CI | `chimol run …` | exit code 0/1/2, `--json` document, `--png` |
| an agent (Claude Code, …) | `chimol mcp` | six MCP tools, images included |
| an agent, and you want to watch | `agent on` in the window | the same tools, driving your window |

**The agent skill.** `chimol/agent/skill/SKILL.md` is a self-contained guide for
an agent: the work loop, selections, representations, colours, camera, queries,
rendering and every file format, with the pitfalls found by running them. Hand
it to any agent: `chimol skill --install` puts it in `~/.claude/skills/chimol/`
(Claude Code loads it on demand); `chimol skill` prints it; the MCP server also
serves it as the resource `chimol://skill` and the prompt `chimol`.

## Python

```python
from chimol.agent import Session

s = Session(size=(1024, 768))          # real viewer, offscreen GPU, no window
r = s.run("fetch 1crn; as cartoon; color ss; orient")
assert r.ok, r.errors
s.run("count_atoms name CA").value     # 46
s.run("get_chains").value              # ['A']
s.render("crn.png", 1600, 1200)        # same renderer as the window, supersampled
s.render("crn_ray.png", 1600, 1200, ray=True)   # ray-traced
s.run("save /abs/crn.glb").files       # ['/abs/crn.glb'] -- what the run wrote
s.state()                              # objects, selections, view, frame
s.commands("surface")                  # catalog rows
s.describe("png")                      # parameters, defaults, doc
```

`Session(gpu=False)` skips the renderer: faster to start, runs every command,
cannot `render`. Every command that computes something (`count_atoms`,
`get_view`, `get_extent`, `get_area`, `distance`, `intra_rms`, …) puts its
return value in `Result.values`. Large arrays are summarised (shape, dtype,
min/max/mean, head) instead of being sent in full.

Every `Result` lists the files the run wrote (`files`, absolute paths) and
includes Python output (`iterate ..., print(...)`) in `messages`.

## Writing files

`save` routes by extension: `.pdb`/`.pqr`/`.cif`/`.xyz` structures (with a
selection: only those atoms), `.glb`/`.obj`/`.ply`/`.stl`/`.wrl` meshes of what
is drawn, `.png` images, `.cms`/`.pse` sessions. Formats chimol cannot write
(`.sdf`, `.mol2`, `.gro`, ...) are an error, not PDB text under that name.
Images: `png file, w, h[, dpi=300][, transparent=1][, ray=1]`, `ray file, w, h,
ao=16`, `movie orbit.gif, 36`.

`cmd.capture()` is the seam underneath: a context manager on the command
layer that records messages, errors and return values while still showing
them at the prompt.

## Shell and CI

```sh
chimol run 1abc.pdb -e "as cartoon; color ss; orient" --png fig.png --size 1600x1200
chimol run figure.cml --json > result.json      # one JSON document on stdout
chimol run 1crn -e "count_atoms name CA" --json --no-gpu
chimol commands color                           # what exists, by substring
chimol describe png                             # one command in full
```

Inputs are structure files (`load`), `.cml`/`.pml` scripts (`@file`), or
anything else as a PDB id (`fetch`). `run` stops at the first error and exits
1 (`--keep-going` runs on); bad usage exits 2.

## Agents (MCP)

Register the server once (Claude Code):

```sh
claude mcp add chimol -- chimol mcp
```

Tools: `chimol_run`, `chimol_render` (returns the image), `chimol_state`,
`chimol_commands`, `chimol_describe`, `chimol_status`. The server sends
usage instructions on `initialize`, so an agent knows to look a command up,
run it, check `errors`, and render to verify what it changed.

### Watching an agent work

Start chimol and let agents in:

```sh
chimol 1crn.pdb -c "agent on"        # or type `agent on` at the prompt
```

The window listens on 127.0.0.1 and writes its port and a random token to
`agent.json` in the settings directory (`~/.chimol` by default, mode 0600).
`chimol mcp` checks that file on every call: while the window is open, the
agent's commands run *in it* (on the window's own event loop, so they are
safe) and show in its log; when it closes, the agent falls back to a headless
viewer. `agent off` stops listening; `agent status` says which. `chimol mcp
--headless` never drives a window.
