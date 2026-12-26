# Neural-network column physics (opt-in, inference only)

Phase P2 of [the differentiable/hybrid plan](dev/DIFFERENTIABLE-HYBRID-PLAN.md).
A **column model** maps the state of a model column to physical
tendencies. woof can run one in place of a physics scheme's tendencies, or
add one as a learned residual to them. A run that does either is **not
WRF-identical**. The identity door (`GPUWM_WRF_EXACT=1`) refuses it, and
every record of such a run says so.
A configuration that names no column model imports no NN runtime and
launches nothing extra; `tests/test_nn_default_path_imports.py` checks
this for the default doors.

This page covers the parts every seat shares: the artefact, the runners
and the safety layer. The seats, the configuration keys and the
training-data tap are described in the sections below as they land.

## The artefact

A model is a directory holding `manifest.json` and the weights file it
names (`woof/nn/manifest.py` documents every key):

| key | meaning |
|---|---|
| `schema` | `woof.nn.column-model/v1` |
| `name` | the model's name, carried into run records |
| `format` | `mlp-npz`, `mlx-safetensors`, `torchscript` or `torch-export` |
| `weights`, `weights_sha256` | the weights file and its SHA-256, checked on every load |
| `inputs`, `outputs` | `{name, units, levels}` per field, in feature order; level 0 is the lowest model level, and a surface field has `levels = 1` |
| `normalisation` | `input_mean`, `input_std`, `output_mean`, `output_std` per feature; the runners apply them |
| `bounds` | `input_min`, `input_max` per feature: the range the model was trained on |
| `output_limit` | optional `|output|` bound per feature |
| `architecture` | `{kind = "mlp", hidden = [...], activation}` for the MLP formats |
| `training` | free-form provenance |

`mlp-npz` (layers `w0, b0, w1, b1, ...`, each `w` shaped `(out, in)`)
runs on every backend, so a single artefact gives the same model on CUDA
and on Metal. `woof.nn.manifest.write_mlp_artefact` writes one. A
TorchScript or `torch.export` module takes `[column, n_inputs]`
normalised float32 and returns `[column, n_outputs]`; these formats run on
PyTorch: on CUDA, or on Metal with `backend = "torch"` (torch-MPS, see
"Runners and array exchange"). `mlx-safetensors` runs on Metal only.

The restart identity of a run binds the artefact's weights and manifest
hashes (`ColumnModelManifest.identity()`), so a resume onto different
weights is refused.

## Runners and array exchange

`woof.nn.models.load_column_model(path, backend="auto")` returns a
callable that maps `[n_inputs, column]` to `[n_outputs, column]` in
physical units, as arrays of the same kind as its input:

- **CUDA: PyTorch.** CuPy arrays reach torch through DLPack with no copy,
  and the result comes back the same way. The model runs on woof's current
  CuPy stream. torch is an optional extra, `recast-woof[nn-torch]`, and is
  never a base dependency. Its floor is the torch version the Earth2 door
  pins. The Earth2 doors run torch in a separate interpreter, which cannot
  share device memory with the forecast, so a column model needs torch in
  woof's own interpreter. When torch is missing, the refusal names the
  install line.
- **Metal: MLX.** The facade's arrays are views of `mx.array`s. The model
  reads that storage directly, and its result is wrapped as a new facade
  array, so the model joins woof's lazy graph without a host round trip.
  MLX is already part of `[gpu-mlx]`.
- **Metal: PyTorch (`backend = "torch"`).** torch-MPS reads the facade's
  buffer through DLPack with no copy, after the MLX queue drains, and the
  result comes back as one device copy (MLX cannot wrap a torch buffer).
  The tensor bridge, `woof.grad.bridge`, documents the ordering and the
  refusals ([grad.md](grad.md#the-tensor-bridge)).
- **Host: NumPy.** The reference runner for `mlp-npz`, used by the tests.

`backend = "auto"` follows woof's own backend. Under CUDA with PyTorch not
installed (it is an optional extra), `auto` runs an `mlp-npz` artefact on
CuPy instead, so the model stays on the card; the receipt names the runner
taken. A format that the chosen runtime cannot run is refused by name and
is not converted.

## Safety

`woof.nn.safety.SafetyPolicy` wraps each model call:

- `out_of_range` decides what happens to columns with an input outside the
  trained `bounds`, widened by `margin` (a fraction of the range):
  - `fallback` (the default): those columns keep the physics scheme's
    tendency when the model replaces one, and get no NN increment when it
    adds a residual;
  - `refuse`: stop with the count and the feature most often out of range;
  - `clip`: clamp the inputs into the range.

  The counts are accumulated on the device and read once per report, so
  no per-step synchronisation is added.
- `limit_outputs` clamps each output to the manifest's `output_limit`.
- `positivity` keeps `q + dt * dq >= min(q, 0)` for moisture outputs. For
  a residual the floor applies to the sum of the scheme's rate and the
  model's.
- `fixer` (`none`, `moisture`, `moisture+heat`) shifts the tendency
  uniformly in mass within each column, so that its column integral equals
  that of the replaced scheme (or zero for a residual).

## Recording training data: the tendency tap (WRF route)

`woof run` and `woof go` take `--nn NN.toml`. That file holds one `[nn]`
table:

```toml
[nn]
mode = "tap"            # record only; "residual"/"replace" apply a model (below)
scheme = "pbl"          # pbl, radiation, cumulus or total
tap = "pbl-tap.zarr"    # relative to this file; *.icechunk makes an Icechunk repo
tap_every = 1           # every n-th dycore step
tap_columns = 256       # columns drawn per recorded step, interior only
tap_seed = 0
# levels = 30           # keep the lowest 30 levels of every 3-D field
# inputs = ["theta", "qv", "u", "v", "p", "z", "hfx", "ust"]
# outputs = ["dtheta", "dqv", "du", "dv"]
```

The seat sits where SPPT and SKEBS act: after the step's non-microphysics
physics and before chemistry, IAU and FDDA. On each recorded step it draws
`tap_columns` mass-grid columns at random from the interior. A specified or
nested domain's `spec_bdy_width` ring is excluded. The seat then writes the
following arrays:

- `inputs [sample, n_inputs, column]`: the named fields, levels bottom-up.
  3-D: `theta qv qc qr qi qs qg u v w p exner z dz rthraten`, with `u`, `v`
  and `w` averaged to mass points and `z` measured above the ground.
  Per column: `hgt mu hfx qfx ust tsk znt xland pblh psfc lh coszen`.
- `targets [sample, n_outputs, column]`: the scheme's held tendencies as
  physical rates (`dtheta dqv dqc dqr dqi dqs du dv`). They are decoupled
  by dividing by the coupler's response to a unit rate. On the interior
  this is the exact inverse of the dry-mass coupling in both numerics.
  `du` and `dv` are face-pair means, so they are approximate.
- `time_seconds`, `step`, `column_index` (`j * nx + i`).

The defaults depend on the scheme (`woof.nn.wrf_seat.DEFAULT_INPUTS`,
`DEFAULT_OUTPUTS`). The group attributes give the field specs in the
layout the artefact manifest takes, so a trainer can read
`woof.nn.tap.read_tap(path)` straight into `write_mlp_artefact`.

A scheme's slot holds the tendency of its last call, and `radt`, `cudt`
or a positive `bldt` hold it over steps. So a scheme is recorded only on
steps where it ran, and only on every `tap_every`-th dycore step the seat
sees. The record's `step` counts those steps: an adaptive clock changes
`dt` from step to step, so model time does not name a step, and a resumed
run starts counting again. The columns drawn depend only on `tap_seed` and
the model time, so a resumed run draws the same ones as an unbroken run.
A resumed run trims the store back to its resume time and appends from
there. `total` is recorded on
every such step, and it sums slots held from different steps.

A tap only reads. A tapped forecast is byte-identical to the same forecast
without `--nn`; `tests/test_nn_tap.py` checks this after real steps.
Recording is refused on a multi-domain experiment, on a `[tiles]`-streamed
domain, on an ensemble member leg, and on a store that already exists
unless the launch resumes (`--restart`, `--restart-from`).

## Applying a model (WRF route)

```toml
[nn]
mode = "residual"       # or "replace"
scheme = "pbl"          # pbl, radiation, cumulus or total
model = "pbl-mlp"       # the artefact directory, relative to this file
backend = "auto"        # MLX on Metal, PyTorch on CUDA (CuPy without torch); "torch", "mlx", "cupy", "numpy"
out_of_range = "fallback"
margin = 0.0
fixer = "none"          # "moisture", "moisture+heat"
limit_outputs = true
positivity = true
# device = "cuda:0"
```

The inputs, outputs and levels are the artefact's. Every field must be in
the tap's vocabulary with the same units. The seat runs on every column at
every dycore step, from the time-t state, at the same place as the tap:

- `residual` adds the model's rate to the step's tendencies.
- `replace` uses the model's rate instead of the scheme's. The scheme
  still runs: its rate is what a fallback column keeps, and it sets the
  column budget the fixer reproduces. A scheme held over steps (`bldt`,
  `radt` or `cudt` > 0) is replaced on every step by a rate computed from
  that step's state.

The increment is coupled by `woof.core.physics.couple_column_tendencies`,
the couplers' own path, so the dry-mass weighting, the map factor and the
boundary-ring mask are the scheme's. It is added to a copy of the step's
tendencies, and the scheme's own slot is never written. Momentum goes from
the A-grid to the faces, so a replaced `du`/`dv` is the scheme's faces plus
the coupled difference of the two A-grid rates. Levels above the model's
keep the scheme.

The run prints one line at the end: the mode, the scheme, the artefact,
the runner, and how many column calls were outside the trained range.
`GPUWM_WRF_EXACT=1` refuses an applying mode at the door and again at
attach. A checkpoint written by an applying run carries the artefact's
hashes and the settings (`nn_column_seat` in the header). It resumes only
under the same `--nn` file and artefact, and a checkpoint written without a
model does not resume with one. The seat holds nothing between steps, so a
resumed run computes what the unbroken one does.
`tests/test_nn_apply.py` checks the arithmetic on the host, and the
residual, replace and zero-model runs on CUDA and Metal. A zero residual
leaves every prognostic value unchanged.

The physics registry lists both modes under `nn_column_physics` as
`experimental-runtime` with `wrf_identical: false`.

## Training a model, and a worked example (WRF route)

`python -m woof.nn.train TAP OUT` trains a small float32 MLP on a tap
store with NumPy alone, and writes an `mlp-npz` artefact that runs on every
backend. It uses Adam with minibatches. The last `--holdout` fraction of
recorded steps (default 0.2) is kept out, so the score is out of sample in
time. The manifest's statistics come from the training samples:
- normalisation;
- the trained input range that the safety screen uses;
- `output_limit` (twice the largest target seen per level, floored at a
  hundredth of the field's largest level limit, so a level that never saw a
  non-zero target is not clamped to zero online).

By default the tap's targets are the scheme's own tendency, so a trained
artefact is an emulator of the scheme, for `mode = "replace"`. A residual
model needs a reference target. On hex that target is the increment of
analysis nudging. Run with `--nudging CFG --nudging-analysis INIT ...` (grid
nudging toward analyses on the run's mesh, `woof.hex.fdda_nudging`) and tap with
`tap_target = "nudging"`. The record then holds, at each sampled step, the
nudging's increment to the held theta and moisture sources, decoupled into
rates exactly as the scheme's are: what the model lacked to stay on the
analyses. This follows Watt-Meyer et al.'s nudging-tendency correction. The
tap only reads: a nudged run that taps is byte-identical to the same
nudged run without `--nn`. `tap_target = "nudging"` is refused without
nudging, on the WRF route, and in an applying mode. The trainer marks each
artefact's `training.intended_mode` as `replace` (a physics tap) or
`residual` (a nudging tap), and both seats refuse an artefact in the
other mode. A sampled step the nudging leaves alone (past `gfdda_end_h`)
records nothing, so the record holds no false zero targets.
Samples are ordered by model time before the split, and a time recorded
twice (a resumed run appends) keeps its last record.

Several taps train one model: `python -m woof.nn.train TAP [TAP ...]
OUT` pools them (other cycles, seasons or meshes; their fields must
agree). Each store is split on its own, as above. A store named with
`--validate TAP` is held out whole, so the score is out of sample in
weather as well as in time; the `--holdout` tail then defaults to 0.
`--inputs a,b,...` keeps a subset of the tap's input fields and `--levels
N` the lowest N levels of every 3-D input and output, so one broad tap
serves several models. A store may be named only once, so a
`--validate` store is never also trained on. `--keep-best` keeps the
epoch with the lowest held-out error; the held-out scores are then those
of the selection (`selected_on_held_out` in the table), so score a further
cycle for an unbiased number. For each held-out store the report gives the R² per output
and, for each `--margins` value (default `0,0.1,0.3`), the fraction of its
columns outside the trained range widened by that margin: the share that
`out_of_range = "fallback"` would leave to the scheme. It also names the
input fields most often outside the range at the smallest margin, as the
share of columns with any level of the field outside.

Its `training` table records the taps, the splits, the hyper-parameters and
the held-out R² per output. The trainer demonstrates the workflow and is
not meant as a research trainer: anything that writes the same artefact
can be used in its place.

`tools/nn_seat_cost.py MODEL` measures what an applying seat adds to a
dycore step on this machine's backend. It also times the model call alone.

The worked example (P2.5) uses one real-data case: a 9 km, 80 x 100 x 49
domain run for 24 h with an adaptive time step (about 1400 steps), with
YSU, the revised MM5 surface layer and WSM6.

1. **Record.** `--nn` tap of `pbl` (default inputs and outputs, every 4th
   step, 256 columns). This gave 352 samples, and the tapped forecast's
   3849 history variables were byte-identical to the plain run's over all
   25 frames.
2. **Train.** `--hidden 256,256 --epochs 40` took 25 s on the CPU.
   Held-out R² (last 20 % of the day): dtheta 0.78, dqv 0.69, dqc 0.82,
   du 0.53, dv 0.57. (This artefact was trained before the per-level
   output-limit floor, so levels that saw no target were clamped to zero
   in the runs below.)
3. **Run online.** `mode = "replace"`, `scheme = "pbl"`, with fallback,
   output limits and positivity on, for the full 24 h. The table gives the
   RMSE against the physics run, averaged over the 25 hourly frames, on
   the interior (5-column ring excluded). TH10 is potential temperature
   over the lowest 10 levels. "Zero model" replaces the PBL tendency with
   zero, as a baseline for what dropping the scheme costs.

   | run | T2 (K) | U10 (m/s) | V10 (m/s) | Q2 (g/kg) | HFX (W/m²) | TH10 (K) |
   |---|---|---|---|---|---|---|
   | emulator, CUDA (torch) | 0.60 | 0.67 | 0.59 | 0.30 | 4.2 | 0.40 |
   | emulator, Metal (MLX) | 0.60 | 0.67 | 0.59 | 0.30 | 4.2 | 0.40 |
   | zero model, CUDA | 1.29 | 2.20 | 1.78 | 0.40 | 12.1 | 0.73 |

   The emulator run stayed stable for the whole day on both backends.
   About 14 % of column calls fell outside the trained range (one day of
   training data) and kept the scheme's tendency. The error grows from
   0.35 K T2 at 3 h to 1.0 K at 24 h.
4. **Restart.** A replace run resumed from its 12 h checkpoint reproduces
   the unbroken run byte for byte: every history variable over the last 12
   frames, and every final restart array.
5. **Cost.** `tools/nn_seat_cost.py`, same grid size (8000 columns, 349
   inputs, 245 outputs, 256 x 256 tanh MLP):

   | backend | dycore step | seat per step | model call |
   |---|---|---|---|
   | CUDA (A6000, shared with other jobs), torch | 29-30 ms | 5.3-6.0 ms | 3.3-3.7 ms |
   | CUDA, numpy runner (host round trip) | 31.5 ms | 265 ms | 125 ms |
   | Metal (MLX) | 32.8 ms | 3.4 ms | 1.05 ms |

   The model call is timed per call, each read back before the next (the
   latency a step pays). The CUDA rows are two runs on a shared card.

## The hex seat (MPAS route)

`woof hex forecast --nn NN.toml` (and `woof hex regional
--forecast-arg=--nn=/abs/NN.toml`) takes the same `[nn]` table on the MPAS
suite route, the hex default. The seat is in
`ResidentNativeCoupling.stage` (`woof/nn/hex_seat.py`): it acts on the
step's held physics sources once they are assembled from
`physics_get_tend`. That is after the regional padding and before SPPT/SKEB,
IAU and analysis nudging add theirs. So the tap records the schemes' own
sum, unperturbed. An applying model's rate is part of the physics source
that SPPT then perturbs, as it would perturb a scheme's. IAU and nudging
increments never reach the model.

Only `scheme = "total"` is available. The held source is the sum of every
non-microphysics scheme (PBL, surface layer, cumulus, radiation,
gravity-wave drag), and the lagged microphysics heating is held apart and
is not part of it. The source is held per unit dry mass, with `m = rho_zz`:

- `scalars[q] = m dq/dt`
- `rho_theta = m (c dtheta/dt + (Rv/Rd) theta dqv/dt)`, with
  `c = 1 + (Rv/Rd) qv` and `theta = theta_m / c` the dry potential
  temperature. This is MPAS's coupling into the modified potential
  temperature `theta_m`, so `rho_theta / m` is `dtheta_m/dt`.

The seat divides by `m` and inverts the theta conversion with the cell's
own `theta_m` and `qv`. An increment is coupled back the same way:

- `dtheta` is dry theta, in K s-1.
- `dtheta_m` is modified theta, in K s-1. A model writes one of the two.
- A `dq*` rate is in kg kg-1 s-1. A `dqv` increment also enters `theta_m`
  through the vapour term, as the scheme's does.

Momentum (`du`, `dv`) is refused, because the held momentum source is
edge-normal and the seat has no cell-to-edge projection yet.

The hex vocabulary has two kinds of input. The level-wise inputs, bottom-up,
are:

- `theta`, `theta_m`, `qv` ... `qg`;
- `u`, `v` (the reconstructed cell winds);
- `w` (the mean of the layer's two faces);
- `p`, `exner`, `rho` (dry density, `zz rho_zz`);
- `z` (layer centre above the ground), `dz`.

The cell inputs are `hgt`, `hfx`, `qfx`, `lh`, `ust`, `znt`, `pblh`, `tsk`,
`xland` and `psfc`, plus the radiation context `coszr` (cosine of the solar
zenith angle), `gsw` (net shortwave at the ground) and `glw` (downward
longwave at the ground), all as of the last radiation call (a run without
radiation leaves them at zero). They are read from the MPAS physics pools. `dx` is the cell's spacing in metres,
`sqrt(areaCell)` from the mesh (scaled by the Earth's radius on a
unit-sphere mesh): one model can then serve a variable-resolution mesh, or be
trained on taps pooled from meshes of different spacing.

On a limited-area mesh the columns follow the boundary rings:

- The tap draws only interior cells (`bdyMaskCell == 0`) and never the
  padded garbage cell. The draw is keyed by the seed and the model time, so
  a resumed run draws the same cells as the unbroken one.
- An applying seat writes every cell outside the specified zone
  (`bdyMaskCell < 6`, the cells nudging writes). The specified zone takes
  the boundary tendencies and is left alone.

What the seat refuses:

- an applying mode under `--physics-mode exact` or `GPUWM_WRF_EXACT=1`;
- `--members` rosters, `--samehost-devices`, `--hosts` and
  `--fullstep-local-timestep`, at the door;
- a moving region;
- the WOOF-physics route (`--physics ...`, `--physics-suite
  arwen_mpas_column`).

On the WOOF-physics route, a column model belongs in a backend row instead
(below).

An applying run seals the settings and the artefact's hashes in the
route's checkpoint carrier (`nn`). A resume checks them with
`woof.nn.hex_seat.check_carried`, and refuses a different model, a model
added to a checkpoint written without one, and the reverse. A native MPAS
restart file that carries no route carrier (an exact-mode restart) holds no
such identity, so the seat cannot check it. The model still screens the
specified zone's columns, which it never writes, so
`out_of_range = "refuse"` and the range counts see them too.

`tests/test_nn_hex_seat.py` checks on the host:

- that decoupling inverts MPAS's coupling;
- the tap's columns and rates;
- the residual, replace, positivity, fallback and refusal paths.

`tests/test_nn_hex_gpu.py` (opt-in, `WOOF_HEX_VARRES_CASE`) runs short
regional forecasts on a uniform and a variable-resolution mesh. It checks
three things:

- a tapped run is byte-identical to the plain run under fast and strict
  numerics, with its columns interior;
- a zero residual leaves every history variable unchanged;
- a constant `dtheta` residual warms the levels it spans by about
  rate x time.

### Results on hex (the plan's G2 gate)

Two regional meshes around one point, both on the MPAS suite route
(`convection_permitting`):

- uniform: 12 km, 250 km radius, 2107 cells, 55 levels;
- variable resolution: 3 km over a 100 km radius grading to 96 km, 4565
  cells.

Steps:

1. **Record.** A 120 h tap (`scheme = "total"`, 256 interior columns, every
   10th step on the uniform mesh and every 40th on the variable one) from a
   GFS cycle five days before the evaluation cycle. Each tapped run was
   byte-identical to its plain run (`tests/test_nn_hex_gpu.py` checks
   this on both meshes, fast and strict).
2. **Train.** `python -m woof.nn.train` with `--hidden 256,256 --epochs 20
   --holdout 0.1` took about 40 s per mesh on the CPU, on 138240 columns
   (540 recorded steps). The last 60 steps (10 %) were held out:

   | mesh | dtheta R² | dqv R² | dqc R² | (train R²) |
   |---|---|---|---|---|
   | uniform 12 km | 0.28 | 0.11 | 0.08 | 0.79-0.87 |
   | variable 3-96 km | -0.53 | -0.98 | -2.71 | 0.74-0.84 |

   Five days of one mesh do not generalise in time: the emulators are
   poor, and the variable-resolution one is worse than a zero model.
3. **Run online.** `mode = "replace"`, with fallback and `margin = 0.3`,
   120 h from the evaluation cycle. The margin was needed because pressure
   aloft in the evaluation week lies outside the training week's range.
   Even with it, most column calls fell back to the schemes:

   | mesh, backend | stable 120 h | column calls outside the range |
   |---|---|---|
   | uniform, CUDA (torch) | yes | 88 % (11.2 M of 12.6 M) |
   | uniform, Metal (MLX) | yes (max \|w\| 0.38 m/s) | 88 % |
   | variable, CUDA (torch) | yes | 89 % (97.4 M of 109.6 M) |

4. **Mass budget.** Area-mean surface pressure and precipitable water over
   the interior cells, compared with the physics run:

   | mesh | psfc change, physics / NN (Pa) | max \|NN - physics\| psfc | max \|NN - physics\| PW |
   |---|---|---|---|
   | uniform | -1742.9 / -1743.3 | 5.7 Pa | 0.37 mm |
   | variable | -1698.5 / -1699.4 | 14.1 Pa | 0.18 mm |

   The area-mean surface-pressure changes differ by under 1 Pa; the maxima
   are over all hourly frames. The NN runs keep the budget to the physics
   run's level.
5. **Scorecard.** The scorecard uses WIS2 land SYNOP T2 (lapse-corrected
   to the model height), 10 m wind and radiosonde temperature. Model and
   observation are paired by station and lead. The test is a station-block
   bootstrap (5000 draws) of the RMSE difference, NN minus physics; a
   difference above zero means the NN run is worse.

   | mesh | T2 RMSE physics / NN (K) | difference, 95 % CI | pairs, stations |
   |---|---|---|---|
   | uniform | 1.954 / 2.103 | +0.15 [+0.05, +0.26] (worse) | 8381, 141 |
   | variable | 1.511 / 1.450 | -0.06 [-0.11, -0.01] (better) | 5105, 86 |

   The 10 m wind and sonde scores have only one or two stations in these
   domains. They are too few to test.

6. **Cost.** The cost of the seat per step (2107 columns, 445 inputs, 165
   outputs, 256 x 256 tanh MLP) is the difference in the median step time
   between plain and NN runs of the same 6 h, run in pairs:

   | backend | plain step | NN step, minus plain, per pair |
   |---|---|---|
   | Metal (MLX) | 198-205 ms | +4.4, +1.5, +2.7 ms (1-2 %) |
   | CUDA (A6000 shared with other jobs), torch | 101-102 ms | +1.6, -29.6, -0.2, +10.7 ms |

   On CUDA the card was shared, so the step-time noise is larger than the
   seat's cost and the cost is not resolved there. The model call alone is 3.3-3.7 ms for 8000 columns on the
   WRF route (above).

The gate's verdict:

- **Pass:**
  - With the option absent, the identity tests are unchanged.
  - The NN runs are stable for 5 days on both meshes on CUDA, and on the
    uniform mesh on Metal.
  - The mass budget closes to the physics run's level.
  - Cost is measured on both backends: 1-2 % of a step on Metal; within
    the noise of a shared card on CUDA.
- **Fail:** the scorecard criterion, on the uniform mesh. T2 there is worse
  than the physics run at 95 %. The variable mesh is better at 95 %, but
  with 88-89 % of column calls falling back, the model acts in few
  columns. Neither result shows that the emulator has skill.

Passing the scorecard criterion needs broader training data (several
cycles and seasons, both meshes) so that fewer columns fall back, and a
better trainer than the NumPy example.

#### P2.6: broader data, a residual target, a dx input (G2 re-run)

The re-run follows the steps above with the same meshes, scorecard
(`tools/nn_g2_scorecard.py`) and tests. Every cycle is a 00 UTC GFS cycle in 2026. Training cycles,
validation cycle and evaluation cycle are disjoint, and the mode, model
and margin were chosen on the validation cycle alone:

- training: 02-10, 04-20, 07-15, 08-25, 10-12 and 11-02 (48 h uniform-mesh
  taps; 24 h variable-mesh taps of 02-10, 07-15 and 11-02);
- validation: 10-28 (120 h uniform, 72 h variable);
- evaluation: 11-07, 120 h. The WIS2 observations of that window end 59 h
  into the run, so the scored leads are 0-59 h.

The inputs add `dx` and the radiation context `coszr`, `gsw` and `glw`.

1. **Data breadth.** Offline fallback at `margin = 0.1` on the validation
   tap (uniform mesh, `replace`), against the number of training cycles:

   | cycles | columns outside the range | dtheta R² |
   |---|---|---|
   | 1 | 100 % | -0.81 |
   | 2 | 16 % | -0.51 |
   | 4 | 10 % | 0.20 |
   | 6 | 6.3 % | 0.31 (dqv 0.11, dqc 0.31) |

2. **Residual target.** `tap_target = "nudging"` (grid nudging toward
   6-hourly GFS analyses on the same mesh, 3e-4 s⁻¹) recorded the nudging
   increment on the same six cycles, and a `residual` model was trained on
   it (held-out dtheta R² 0.24, 0.25 against a zero model). Online on the
   validation cycle (uniform, 120 h, 15814 pairs at 132 stations, physics
   T2 RMSE 2.12 K):

   | arm | margin | T2 RMSE NN - physics (K), 95 % CI | calls falling back |
   |---|---|---|---|
   | replace | 0.1 | -0.069 [-0.111, -0.026] | 38 % |
   | replace | 0.3 | -0.066 [-0.113, -0.017] | 33 % |
   | replace | 1.0 | -0.062 [-0.110, -0.012] | 33 % |
   | residual (nudging increment) | 0.3 | +0.239 [+0.176, +0.305] | 21 % |
   | residual, 18 inputs | 0.3 | +0.172 [+0.120, +0.229] | 36 % |

   The residual arms cooled T2 by about 0.9 K. `replace` with margin 0.1
   was chosen.
3. **dx and the variable mesh.** A model pooled from the six uniform taps
   and the three variable-mesh taps covers the variable mesh's `dx`
   (14 % offline fallback on its validation tap, against 81 % for the
   uniform-only model, which falls back wherever `dx` is not 12 km). Online
   on the variable mesh's validation cycle (72 h, 5659 pairs at 78
   stations, physics 1.77 K) it was much worse, +1.09 [+0.97, +1.21] K
   (T2 bias -0.69 to -1.89 K). The uniform-only model was not worse,
   +0.03 [-0.04, +0.10] K, with 69 % of calls falling back. The
   uniform-only model was chosen for both meshes.
4. **Evaluation** (11-07, 120 h, `replace`, margin 0.1):

   | mesh, backend | stable 120 h | T2 RMSE physics / NN (K) | NN - physics, 95 % CI | pairs, stations | calls falling back |
   |---|---|---|---|---|---|
   | uniform, CUDA (torch) | yes | 2.056 / 2.000 | -0.056 [-0.094, -0.020] (better) | 7907, 133 | 94 % |
   | uniform, Metal (MLX) | yes | 2.005 / 1.979 | -0.026 [-0.069, +0.019] | 7907, 133 | 94 % |
   | variable, CUDA (torch) | yes | 1.621 / 1.579 | -0.042 [-0.096, +0.010] | 4628, 78 | 97 % |

   Mass budget (interior area means against the physics run, maxima over
   the hourly frames):

   | mesh, backend | psfc change, physics / NN (Pa) | max \|NN - physics\| psfc | max \|NN - physics\| PW |
   |---|---|---|---|
   | uniform, CUDA | -1728.4 / -1726.3 | 8.6 Pa | 0.39 mm |
   | uniform, Metal | -1728.1 / -1727.8 | 8.7 Pa | 0.39 mm |
   | variable, CUDA | -1690.2 / -1690.2 | 10.0 Pa | 0.14 mm |

   In the evaluation week nearly every column falls back. The cause is
   the top ten levels (about 40-10 hPa): early-November stratospheric
   theta and pressure lie below the range of all six training cycles.
   Below them, the columns lie inside it. On the validation
   week, 6 % of the tap's columns fell outside offline. Online, as the
   NN run's state drifted from the tap's, 33-38 % fell outside (69 % on the
   variable mesh). Nothing was chosen on the evaluation week.
5. **Cost** (plain and NN 6 h runs of the evaluation cycle in pairs,
   uniform mesh; median step):

   | backend | plain step | NN step, minus plain, per pair |
   |---|---|---|
   | Metal (MLX) | 188-197 ms | +0.6, +1.0, +3.6 ms (0.3-1.9 %) |
   | CUDA (A6000 shared with another job), torch | 91-93 ms | +7.3, +5.4, +8.0 ms (6-9 %) |

The gate's verdict: **met on its stated criteria.** With the option
absent, the identity tests are unchanged. The NN runs are stable for 5
days on both meshes (and on Metal on the uniform one). The mass budget
closes to the physics run's level, and cost is measured on both backends.
The T2 scorecard is not worse than the physics run at 95 % on either
mesh or backend, and is better at 95 % on the uniform mesh on CUDA.

The result is weak evidence of skill: 94-97 % of column calls fell back to
the schemes in the evaluation week. The next step is a model whose screen
covers the stratosphere: train only the lowest 44 levels (`--levels
44`; the schemes keep the levels above), or tap winter cycles. It needs a fresh evaluation
cycle, because this one has now been seen.

#### P2.7: the lowest 44 levels (fallback fix)

The P2.6 model fell back on 94-97 % of column calls in the 11-07 week
because the top ten levels lay outside the training range. P2.7 retrains
the same six taps with `--levels 44` (the schemes keep the levels above);
no new tap was needed, so it was the cheaper of the two routes (the other,
winter taps, needs GPU recording runs of 48 h per cycle). Everything else
is as P2.6 (same taps, validation cycle 10-28, `replace`, margin 0.1,
uniform-mesh model for both meshes). On the validation cycle's tap the
offline fallback is unchanged (6.2 %) and R² is lower (dtheta 0.20, dqv
-0.03, dqc 0.16, against 0.31, 0.11, 0.30). The mechanism check is the 11-07
tap, which the 55-level model fell outside on 90 % of columns at margin 0.1
(theta and p) and the 44-level model on 0.17 %.

The fresh evaluation cycle is 11-04, 120 h. The WIS2 store holds
observations only from 10-27 to 11-09, so a cycle with observations that is
neither a training tap, the validation cycle nor 11-07 has to sit in that
window. 11-04 starts where the 11-02 tap ends. It shares weather with
the 11-07 week, but nothing was chosen on it. 15902 pairs at 133 stations
cover leads 0-119 h.

| mesh, backend | T2 RMSE physics / NN (K) | NN - physics, 95 % CI | calls falling back |
|---|---|---|---|
| uniform, CUDA (torch) | 1.789 / 1.835 | +0.046 [-0.032, +0.122] | 21 % |
| uniform, Metal (MLX) | 1.818 / 1.858 | +0.040 [-0.043, +0.123] | 21 % |
| variable, CUDA (torch) | 1.703 / 1.733 | +0.030 [-0.052, +0.104] (9353 pairs, 78 stations) | 66 % |

The fallback fell from 94-97 % to 21 % on the uniform mesh, but T2 is not
better than the physics run (the P2.6 gain of -0.06 K on 11-07 does not
reproduce; it is not worse at 95 % either, and the NN runs are 0.1-0.2 K
colder in bias). The variable mesh still falls back on 66 % of calls:
its `dx` lies outside the uniform-only model's range. The result is no
evidence of skill. Cost, uniform mesh, 6 h plain/NN pairs of this
cycle on an idle A6000 (no other process on the card): plain 80-85 ms per step, NN
+4.1, +1.3, +5.7 ms (2-7 %).

### A column model as a backend row

`woof.nn.hex_backend.NNColumnBackend` is an example
`woof.hex.physics_seam.PhysicsBackend`. It runs an inner backend on a
`ColumnBatch` and adds (`residual`) or substitutes (`replace`) a column
model's rates, under the same safety policy. It returns uncoupled rates,
which the seam's `unpack_mpas_tendencies` couples to dry mass. The batch's
winds are cell-centred, so `du`/`dv` are available there.
`tests/test_nn_hex_backend.py` runs it CUDA-free on
`DeterministicNumpyBackend`.

The example is not registered in woof's own metadata, because the row
lookup on every forecast would then import `woof.nn`. A third party ships
a row from its own distribution:

```toml
[project.entry-points."woof.hex.rows"]
my_nn_rows = "my_package.rows:rows"
```

Here `rows()` returns `PhysicsBackendRow` entries under new names (rows
are never rebound), and the row's adapter module publishes
`build_column_backend(row, **kw)`.

## Standing in for a scheme: `mode = "substitute"` (both routes)

`residual` and `replace` act on the tendencies a step holds after the schemes have run. The scheme's cost is
paid either way. `substitute` sits at the scheme's call site instead (`woof.core.emulator_seam`), so on a
substituted call the scheme does not run. This is the mode that saves wall time. The only scheme so far is
radiation:

```toml
[nn]
mode = "substitute"
scheme = "radiation"
model_sw = "rrtmg-sw-l49"      # shortwave artefact
model_lw = "rrtmg-lw-l49"      # longwave artefact (the WRF route needs both)
backend = "auto"
out_of_range = "fallback"      # run the scheme on a call with any out-of-range column
```

The call sites are listed below. Radiation cadence is unchanged: `radt`, or `config_radtsw_interval` and
`config_radtlw_interval`.

| route | call site | artefacts |
|---|---|---|
| WRF | `PhysicsDriver._run_radiation` (one LW+SW call, returns a `RadiationResult`) | `model_sw` and `model_lw` |
| hex (MPAS suite) | `rrtmg_sw_v842.shortwave_slot`, `rrtmg_lw_v842.radiation_lw_slot` (engine call only; the slot's pool reads and writes are unchanged) | either or both |

Both routes hand the model the same columns: `[feature, column]`, levels bottom-up, on the run's own model
layers. An artefact is trained for one layer count. The vocabulary is `woof.nn.substitute.VOCABULARY`:

- 3-D fields: `p` (Pa), `t` (K), `dz` (m), `qv`, `qc`, `qi`, `qs` (kg kg-1), `cldfra`;
- 3-D effective radii: `re_cloud`, `re_ice`, `re_snow` (um; WRF state `effc`/`effi`/`effs`, MPAS
  `re_cloud`... converted from metres; zero where the scheme passes none);
- 2-D fields: `tsk` (K), `albedo`, `emiss`, `xland`, `coszen`, `solcon` (W m-2, the call's
  normal-incidence top-of-atmosphere shortwave);
- WRF route only: `o3` (3-D, volume mixing ratio), the CAM ozone climatology at the call under `o3input = 2`.

Outputs:

- SW: `rthratensw` (K s-1) and the fluxes `swdnb`, `swupb`, `swdnt`, `swupt` (W m-2). Optional: the
  clear-sky fluxes, `swddir` and `swddif`.
- LW: `rthratenlw` and `lwdnb`, `lwupb`, `lwupt`, plus optional clear-sky fluxes.

Some quantities come from the stand-in or the model's own outputs, not from the network:

- `coszen` is the interval-midpoint zenith cosine, computed the way each route's scheme computes it;
- GSW is `swdnb - swupb`, and OLR is `lwupt`;
- shortwave outputs are zero where the sun is down.

On hex, slot outputs the artefact does not provide (clear-sky fluxes, the direct/diffuse split) are written
as zero on every call (including calls where a column fell back) and listed under `not_emulated` in the
receipt. On the WRF route, the top/bottom boundary fluxes that
RRTMG and RTE+RRTMGP declare (`swupt` ... `lwdnbc`) are the artefacts' outputs of the same names; any the
artefacts lack are written as zero and listed under `not_emulated`. Other optional outputs stay unset, which the
radiation driver handles as for any scheme that does not compute them. The WRF route refuses, at launch,
configurations that read a product the stand-in cannot make: `rrtmg_spectral_output`, aerosol optical depth
(`aer_opt` 1/2), the column land surface's spectral shortwave, `swint_opt = 1` without a `swddir` output, the
urban canopy's direct/diffuse shortwave without `swddir`/`swddif` outputs, and OLR without an `lwupt` output. The clear-sky
surface shortwave history (SWDOWNC/SWDDIRC) is the `swdnbc`/`swddirc` outputs, zero and listed under
`not_emulated` where missing. Hex refuses spectral output and the aerosol-aware shortwave call
(`mp_thompson_aerosols`, TEMPO aerosols).

The following are refused:

- exact mode (`GPUWM_WRF_EXACT=1`; hex `--physics-mode exact`);
- artefact fields outside the vocabulary, or a layer count other than the run's;
- the WRF route without both artefacts;
- an `o3` input on hex, or on the WRF route with `o3input` other than 2;
- sparse radiation;
- SPPT/SKEBS on the WRF route;
- radiation slots other than the MPAS-suite RRTMG ones. RRFS suites are not covered yet.

The receipt (`nn_column_seat`) records:

- both artefacts' names and SHA-256;
- the seats;
- per side: the calls, the scheme calls a fallback made, and the out-of-range counts;
- `not_emulated`.

The checkpoint and the hex carrier bind the same identity.

On the WRF route the receipt as the seat's close reports it (its counts at the end of the
run; after a restart `calls` covers the resumed process only) is `nn_column_seat` in the run capsule's
`receipts` and in `report.json`.

### Training data for a stand-in: the radiation call tap

`mode = "tap"` with `tap_target = "call"` records the radiation call itself at the substitute seats, on both
routes. The scheme runs on every call and its outputs are used unchanged, so the forecast is the one without
`--nn` and a checkpoint binds nothing:

```toml
[nn]
mode = "tap"
scheme = "radiation"
tap_target = "call"
tap = "taps/edi"        # writes taps/edi/sw and taps/edi/lw (tendency-tap stores)
tap_columns = 3000      # columns drawn per recorded call
tap_every = 1           # every n-th radiation call
```

Each side's store holds the inputs the stand-in would be handed (`woof.nn.substitute.SW_TAP_INPUTS` /
`LW_TAP_INPUTS`: the vocabulary above, with the effective radii and, for the shortwave, `solcon`) and every
output in the substitute's output vocabulary that the scheme produced,
on the run's own layers. Where a route passes no radii they are recorded as zero. `inputs`, `outputs` and
`levels` are not taken. A resumed run is refused (the store exists); record a fresh store instead.

`tools/rad_emulator.py` trains one artefact per side from such taps, scores it against fixed gates on held-out
taps, and checks it on every runner the host has (see its docstring). The tap does not record `o3`:
`rad_emulator.py ozone --tap TAP --case CASE.toml` writes it beside the tap (`sw_o3.npy`, `lw_o3.npy`) from the
case's grid and each recorded call's time and pressures, and `train --extra o3` reads it.

### Shortwave per unit incident flux

A shortwave artefact may declare `training.sw_scale = "incident"`. Its network then predicts every output per
unit of the column's incident top-of-atmosphere shortwave, `solcon * coszen`, and the stand-in multiplies by it.
Radiative transfer is linear in the incident flux at a given zenith angle, so this is exact, and it removes the
seasonal solar-constant dependence from what the network has to learn. `solcon` comes from the call: the hex
slot's own controls, or WRF `radconst` at the call's julian day on the WRF route.

### RRTMG stand-ins: gates and results (December 2026)

Two artefact families were trained with `tools/rad_emulator.py` from radiation call taps, 24 h GFS-initialised
forecasts. The training data are woof's own RRTMG output on GFS (public domain). Both pairs are in the repository,
but not in the wheel:

| pair | for | use |
|---|---|---|
| `woof/nn/artefacts/rrtmg-hex-l55` | hex, 55-level meshes on MPAS suites with RRTMG and no aerosol-aware shortwave (`mesoscale_reference`, `convection_permitting`) | `woof hex forecast ... --nn woof/nn/artefacts/rrtmg-hex-l55/substitute.toml` |
| `woof/nn/artefacts/rrtmg-wrf-l49` | WRF route, the 49-level eta set of `thompson-mp8-ysu-mm5-noah-rrtmg-legacy-v1` (legacy RRTMG, `ra_sw_physics = ra_lw_physics = 4`), `o3input = 2` | `woof go CASE.toml --nn woof/nn/artefacts/rrtmg-wrf-l49/substitute.toml` |

Each directory holds `sw`, `lw` and `substitute.toml`. The taps are not in the repository.

| family | layers | training taps | held out |
|---|---|---|---|
| WRF, 3 km 150x120 | 49 | 45 cases: every season, both hemispheres, tropics, Arctic, desert, snow, high terrain, monsoon; 3000 columns a call. One case (Innsbruck) is a partial tap of 5 calls | two cases, Denver in March and Edinburgh in December |
| hex MPAS suite | 55 | glob-vr global 120-30 km (`mesoscale_reference`), November and June; edi-u12 regional 3 km (`convection_permitting`), November and June; 8192 columns a call | the December cycle of each mesh |

Both families use a SiLU MLP with one scale and one trained range per field, pooled over the field's layers.
Per-layer ranges were tried first. With them, 42 % of the held-out WRF columns had some layer outside the range,
so the stand-in would hand almost every call back to the scheme. The shortwave network predicts outputs per unit
incident flux and is trained on day columns.

**The WRF pair.**
- **Ozone input.** Both WRF artefacts read `o3`, the CAM ozone climatology (volume mixing ratio) the legacy
  scheme itself uses under `o3input = 2`. Without it, the shortwave heating had a 0.17 K/day bias in the top
  layers, where ozone absorption dominates, and no change of network or loss removed it. The seat makes `o3`
  on the WRF route only, from the call's time, the domain's latitudes and the layer pressures: the
  latitude-time interpolation on the host (`wrf_ozone.ozn_latitude_time_int`) and WRF's `ozn_p_int` on the
  device. It equals `woof.core.cam_ozone.CamOzoneState`, which made the training sidecars. A configuration
  with another `o3input`, or hex, refuses an artefact that reads `o3`.
- **Network.** The network is block-masked: one wide block sees every input and predicts every output; a
  clear-sky block sees no cloud fields and predicts only the clear-sky outputs; the longwave adds a surface block
  for the lowest 30 layers and the surface fluxes. The shortwave is 3x1024 (`all:768,clear:256`), 20 epochs.
- **Longwave seeds.** The longwave is two networks with different seeds (3x1280, 45 epochs each), merged by
  `rad_emulator.py merge` into one block-diagonal MLP whose output is their mean (`training.members`). Single
  seeds of the same recipe scored LW level biases from 0.09 to 0.22 K/day on the held-out cases. The 2-seed
  mean, trained on every non-held-out case, was fixed as the shipped protocol before it was scored.
- **Tried and not used.** Stratified sampling by surface albedo, cloud cover and coszen (`--stratify`), a
  per-layer bias penalty (`--bias-penalty`) and extra weight on the lowest layers did not reduce the held-out
  biases. They stay in the tool, off by default.

**Offline gates.** These were fixed before training, in `GATES` and `FALLBACK_CALLS` in the tool. Heating is
in K/day; `level_bias` is the largest per-layer bias. Fluxes are in W m-2 (RMSE / bias). The closure gate
applies to the stand-in's energy-closure residual minus the scheme's own.

Columns are scored as the stand-in runs them with `out_of_range = "fallback"`: a column outside the trained
range takes the scheme's outputs. The share of held-out calls with any such column is gated at 10 %. All
results below had 0 such columns.

| quantity | gate | WRF (`rrtmg-wrf-l49`) | hex (h1) |
|---|---|---|---|
| SW heating | 0.5 / 0.05, level bias 0.15 | 0.093 / 0.005, level bias 0.078 pass | 0.30 / -0.017, 0.11 pass |
| swdnb | 25 / 4 | 4.6 / 0.99 pass | 6.6 / 0.1 pass |
| swupb | 8 / 2 | 3.1 / 0.08 pass | 2.5 / -0.6 pass |
| swupt | 15 / 3 | 4.2 / -0.99 pass | 6.2 / -0.1 pass |
| swdnbc | 8 / 2 | 0.65 / 0.40 pass | 3.0 / -0.4 pass |
| swupbc | 8 / 2 | 1.1 / 0.69 pass | 2.5 / -0.4 pass |
| swuptc | 8 / 2 | 0.49 / 0.04 pass | 2.5 / -0.2 pass |
| swddir | 30 / 5 | 13.9 / 1.99 pass | 17.9 / -0.8 pass |
| swddif | 20 / 4 | 11.8 / -0.97 pass | 15.4 / 0.9 pass |
| swddirc | 30 / 5 | 0.57 / 0.29 pass | not produced by the slot |
| SW closure | 10 / 2 | 2.1 / 0.42 pass | 2.4 / -0.1 pass |
| LW heating | 0.5 / 0.05, level bias 0.15 | 0.22 / -0.014, level bias 0.12 pass | 0.32 / 0.005, 0.12 pass |
| lwdnb | 6 / 1.5 | 1.96 / 0.01 pass | 1.9 / -0.2 pass |
| lwupb | 2 / 0.5 | 0.31 / -0.09 pass | 1.0 / -0.1 pass |
| lwupt | 4 / 1 | 2.2 / 0.46 pass | 2.4 / 0.3 pass |
| lwdnbc | 4 / 1 | 0.35 / 0.16 pass | 1.2 / -0.1 pass |
| lwupbc | 2 / 0.5 | 0.34 / -0.17 pass | 1.0 / -0.1 pass |
| lwuptc | 4 / 1 | 0.36 / 0.23 pass | 0.8 / 0.3 pass |
| LW closure | 10 / 2 | 2.4 / 0.10 pass | 1.4 / 0.3 pass |

swdnt, swdntc, lwdnt and lwdntc pass on both families; the incident flux is exact. Both pairs pass every gate.
An earlier WRF pair, trained on 13 cases without ozone, failed nine of these gates (SW level bias 0.17,
swdnbc bias -5.2, LW level bias 0.22, the surface LW fluxes biased low).

**Forecast drift.** Each row compares a substitute run with the plain run of the same case over 24 h. Gates
were fixed before any substitute run (`DRIFT_GATES`):
- largest hourly domain-mean 2 m T difference ≤ 0.3 K;
- largest hourly 2 m T RMSE ≤ 1.5 K;
- end-of-run domain-mean precipitation, relative difference ≤ 15 %;
- run-mean OLR difference ≤ 4 W m-2, and SWDOWN difference ≤ 15 W m-2;
- condensate path, relative difference ≤ 15 %.

Plain repeats are identical to the first plain run on both routes, so every difference below comes from the
stand-in. Every call in every row was made by the stand-in: no fallback, no NaN.

| case | T2 mean / RMSE (K) | precip | OLR | SWDOWN | condensate | TOA net change (W m-2) |
|---|---|---|---|---|---|---|
| WRF Edinburgh, Dec (held out) | 0.03 / 0.08 | 0.3 % | 0.56 | 0.52 | 0.2 % | -0.24 |
| WRF Denver, Mar (held out; nearly dry) | 0.02 / 0.23 | 1.4 % | 0.33 | 0.24 | 0.2 % | +0.10 |
| hex global, Dec (held out) | 0.02 / 0.34 | 0.001 % | 0.07 | 0.30 | 0.3 % | n/a |
| hex edi-u12, Dec (held out) | 0.02 / 0.08 | 0.1 % | 0.70 | 0.12 | 0.03 % | n/a |

Every case passes every drift gate. The hex history files carry no TOA shortwave, so TOA net is not reported
there.

**Speed, WRF route.** Edinburgh, 150x120x49, `radt` 12 min, `WOOF_STEP_TIMING=1`:

| card | radiation stage, plain | radiation stage, stand-in | speed-up |
|---|---|---|---|
| CUDA A6000, 24 h, CuPy runner | 8.58 s over 119 calls (72 ms/call; 7.0 % of card time) | 6.54 s (55 ms/call) | 1.3x |
| Metal, 3 h, MLX runner | 4.02 s over 14 calls (287 ms/call; 7.1 %) | 1.30 s (93 ms/call) | 3.1x |

On CUDA the longwave network (2x3x1280 on 18 000 columns) takes about 30 ms of each call and the shortwave
3-5 ms. The scheme's own CUDA port has become faster since the first pair was timed (255 ms/call then), so the
gain there is small. Radiation is about 7 % of card time at this cadence, so a whole forecast gains at most that
share.

**Speed, hex route.** Hex has no stage timer. Its receipt's host-wall stage sums are not synchronised with the
card and the card was shared, so they do not settle the cost:
- the global run's outer physics went from 84.9 s to 44.6 s over 480 steps;
- the regional run's went from 67.1 s to 74.0 s.

No hex speed-up is claimed.

**Runners.** Each artefact gives the same outputs on every runner, within 2.2e-6 of NumPy (largest relative
difference):

| runner | per call |
|---|---|
| CuPy on CUDA, 16k columns | 2-30 ms (the WRF longwave is the 30 ms) |
| MLX on Metal | 2-57 ms (the WRF longwave is the 57 ms) |
| torch on MPS (hex pair) | 5-19 ms |

torch was not run on the WRF pair: neither pb's nor the Mac's pixi environment has it. On CUDA,
`backend = "auto"` then takes CuPy (the receipt and the checkpoint identity name it), and every CUDA run above used
it.

## A differentiable scheme through the seat

`woof.grad.kessler.KesslerSeatModel` is Kessler warm-rain microphysics as
a seat column model: it takes the seat's `[column, feature]` batch and
returns `dtheta, dqv, dqc, dqr` for one call of length `dt`. Because it is
torch, autograd gives its tangent-linear and adjoint through the seat's
vocabulary ([grad.md](grad.md#a-differentiable-scheme-kessler)). It is not
a trained model; it tests the seat's wiring and is not an accuracy claim.

## Installing

- CUDA: `pip install 'recast-woof[nn-torch]'`, with the CUDA build of
  torch from the index the Earth2 recipe names
  (`woof/authorities/earth2-models.v1.json`).
- Metal: nothing beyond `[gpu-mlx]`.

No weights ship in the wheel.
