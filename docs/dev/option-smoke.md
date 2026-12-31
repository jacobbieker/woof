# Smoke run of every option

`tools/option_smoke.py` takes every row of the column-physics menu (one option changed at a time from the default),
runs three steps on a small grid, writes a history file and a checkpoint, reads the checkpoint into a fresh start and
takes one more step with both. It finds a kernel that does not compile, a call whose arguments no longer match, and a
carrier that a checkpoint loses. It compares nothing with WRF. Run it after a merge from upstream, and for a PR that
touches the physics driver, a kernel loader or the checkpoint code.

New float arrays start as 1e30, and a history field that still holds it, or a flux, wind or mixing ratio no atmosphere
has, is reported as `impossible`: a fast kernel that leaves out one of the ordinary kernel's outputs is found so.

```
WOOF_BACKEND=cuda python tools/option_smoke.py --route wrf    --numerics fast   --out wrf-fast.jsonl
WOOF_BACKEND=cuda python tools/option_smoke.py --route wrf    --numerics strict --out wrf-strict.jsonl
WOOF_BACKEND=cuda python tools/option_smoke.py --route column --numerics fast   --out column-fast.jsonl
WOOF_BACKEND=mlx  python tools/option_smoke.py --route wrf    --numerics fast   --out metal-wrf-fast.jsonl
```

- `--only pbl. surface_layer.mynn` takes the rows whose names start so; `--part 2/4` takes every fourth row.
- A row that is already in the file is not run again, so an interrupted run goes on where it stopped.
- `refused` is a refusal by name, not a pass. `turbulence.closure-supplied` is always refused (`pbl.sase` runs it).
- Rows need their tables: `woof fetch-tables` for RCON, a build of `tools/cam_tables` for CAM radiation.
- Most of the time goes to compiling. A long part can need more than 3 GB of host memory, so prefer more parts to
  more memory.

The process first takes the state of the command that runs the route: `arwen_door_scope` for WRF,
`woof.hex.turbo_controls.apply_fast_default` for the hex column. A plain Python process has neither, and compiles other
kernel texts than a forecast.

`--route door --case CASE.json` runs `woof hex forecast` itself: the default suite and one row per scheme family, each
once through and once from its checkpoint, with the last history files compared word for word. The first four rows also
go on by `woof resume` and `woof branch`. The `:fast-off` rows
write the checkpoint with `--fast off` and resume without the option. `CASE.json` holds the
arguments of the case: `{"args": ["--grid", "...", "--static", "...", "--init", "...", "--init-source", "GFS",
"--start-time", "...", "--hours", "2", "--dt", "300", "--history-every-minutes", "60"], "checkpoint_hours": 1}`.

Nests, maps and the resume of a whole tree need a real case, started by day: at night the shortwave is zero whatever
it does. Run one more across sunrise, with its checkpoint just before it. A 40 x 40 domain for twenty minutes is enough
(`woof domain`, then edit `nx`, `ny`, `run_seconds` and `restart_interval_s`): run `woof go` on it with one grid, with a
nest (`feedback = 0` and `1`), and with `partial_nest = { k_top = ... }` on the nest, without `--products`, so that the
default maps are drawn. For the hex suites run `woof hex forecast` for one hour on a small regional mesh, once with a
column suite and once with an MPAS suite.

`tools/repair_watch.py OUT -- COMMAND` runs a forecast and writes down each answer its processes give to "does this run
take the repairs?", with the repair macros of the kernel texts. A forecast with `physics.mode = "exact"` must answer no
everywhere: the exit code says so. Run it on one ordinary case under fast numerics after a merge from upstream.
