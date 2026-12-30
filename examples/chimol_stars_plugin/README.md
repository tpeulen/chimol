# chimol-stars — an example plugin

The smallest complete chimol plugin: a representation (`show stars`), a
command (`star_count`), a menu row, a panel (`stars_panel`), a file format
(`.xyzs`), a setting (`star_size`), a key (`j`), and an event subscription.

```bash
cp -r examples/chimol_stars_plugin/chimol_stars ~/.chimol/plugins/stars   # drop-in: no install
python -m chimol            # `show stars` now works; Tools has "Stars: count"
# or:  pip install -e examples/chimol_stars_plugin   (the chimol.plugins entry point)
# at the prompt:  plugins | plugins dir | plugins reload
```

Everything goes through `chimol.plugins.api.PluginAPI` — see `docs/development.md`
in the chimol repository for the API table. To use it without installing
(a test, a notebook): `load_plugins(cmd, [chimol_stars.plugin])`.
