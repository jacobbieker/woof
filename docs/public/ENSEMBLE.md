# Regional research ensembles

`woof ensemble` creates a regional, convection-permitting ensemble from a source analysis or forecast cycle. The WoFS recipe defaults to 36 members, 3 km spacing, about 300 × 300 cells, a three-hour forecast and 15-minute histories:

```sh
woof ensemble --recipe wofs --source era5 --init 2021-12-10T18 \
  --center 36.6,-88.3 --members 36 --hours 3
```

`--source` accepts `era5`, `hrrr`, `gfs` and `gefs`. Supply a UTC cycle supported by the source's archive. Availability and account quotas still apply. ERA5 automatically uses the keyless ARCO reanalysis when no CDS credentials exist. With CDS credentials it uses the ten encoded EDA members; `--era5-provider arco` explicitly selects reanalysis instead. Forecast-source preparation uses the existing source-specific download and preparation chains.

An existing domain config also works:

```sh
woof ensemble regional.toml --recipe wofs --members 36
woof go regional.toml --recipe wofs --members 36
```

The generated config and its `.ladder.json` explain the complete roster before acquisition; a real run writes them beside CONFIG as `CONFIG-STEM.wofs-ID.toml` and `CONFIG-STEM.wofs-ID.ladder.json`, a new `ID` each run, and its receipt names that config. `--dry-run` prints the executable plan without downloading forcing or integrating a member, and leaves nothing beside CONFIG: it names on stderr the two files a real run would write and removes its own. A run refused before it claims its run folder leaves nothing there either. Existing explicitly selected ensemble recipes remain available.

A config may request a fractional-hour duration, such as `run_seconds = 600`. The WoFS recipe preserves that end time and acquires source knots enclosing it for native temporal interpolation. Restart snapshots retain full byte-hash verification; independent files are checked concurrently within the host's CPU allocation.

Forecast-source members prepare concurrently across the host's available CPUs; exact source/physics bindings share one preparation. On each card, WoFS runs as many independent member streams together as live memory admission allows, with a separate queue for each card. An explicit `max_ordinary_members_per_device` still selects a smaller concurrency limit. Checkpointed runs use the same placement, holding diagnostic submissions while each durable restart snapshot seals. Snapshots hard-link member checkpoint sets (write-once, so a seal adds no checkpoint bytes), copy other new files without changing live output metadata, then reuse unchanged sealed copies between generations.

## Member ladder

1. Use the source's own members at the requested cycle: all 31 GEFS members (control plus 30 perturbations), ten ERA5 EDA members with CDS, or the single deterministic analysis/forecast. GFS remains GFS.
2. Use earlier covering cycles, nearest first, up to `--max-lag-hours` (24 by default). HRRR, GFS and GEFS forecasts retain the requested valid-time window, with boundary knots bracketing it. ERA5 analyses have no forecast-cycle lag rung.
3. Fill to the requested count with seeded checkpoint branches of those source states. The initialized parent is saved and restored at model time zero, before perturbation. Parents are shared within a launch only when both the source trajectory and complete physics configuration agree; physics arms keep separate parents. Each fill member receives constant U and V offsets independently drawn in ±`--wind-amplitude` m/s (default 0.5), a surface draw, and a physics arm. These are illustrative research perturbations, with **uncalibrated spread**. No calibration refusal hides the available controls.

Surface fill scales soil moisture by a seeded value in [0.9, 1.1] and offsets sea-surface temperature by a seeded value in [−0.5, 0.5] K. The existing surface-state initializer applies the selected fixed values on the GPU. The control/source/lag members retain their original physics unless `--physics-arms all` is selected. Fill members rotate through these ordinary selectors:

| Arm | Microphysics | PBL | Surface layer |
|---|---:|---:|---:|
| base | config | config | config |
| thompson-ysu | 8 | 1 | 91 |
| thompson-mynn | 8 | 5 | 5 |
| thompson-myj | 8 | 2 | 2 |
| nssl2m-ysu | 18 | 1 | 91 |
| nssl2m-mynn | 18 | 5 | 5 |
| morrison-myj | 10 | 2 | 2 |
| wsm6-ysu | 6 | 1 | 91 |

When the base is a Thompson-family suite (aerosol-aware Thompson `mp_physics` 28, the plain 3 km default since 3.0.8, or Thompson 8 or 38), the fill members take this order instead, so that a 10-member ladder carries Thompson, NSSL and Morrison microphysics rather than Thompson and NSSL only:

| Arm | Microphysics | PBL | Surface layer |
|---|---:|---:|---:|
| base | config | config | config |
| nssl2m-mynn | 18 | 5 | 5 |
| thompson-ysu | 8 | 1 | 91 |
| morrison-ysu | 10 | 1 | 91 |
| nssl2m-ysu | 18 | 1 | 91 |
| thompson-myj | 8 | 2 | 2 |
| morrison-myj | 10 | 2 | 2 |
| wsm6-ysu | 6 | 1 | 91 |
| thompson-mynn | 8 | 5 | 5 |

Every other base, Morrison included, keeps the first table unchanged. An arm set named by a source's adapter or model row is used as named.

Use `--physics-arms fill|all|off`, `--no-surface-fill`, `--wind-amplitude 0`, `--max-lag-hours 0` and `--ensemble-seed N` to choose the mechanisms. A fill with every mechanism disabled would duplicate trajectories and is rejected with that concrete explanation. An authored `member-roster` config selects other supported physics and surface combinations.

## Provenance label contract

There is one label format: **canonical compact JSON** with schema `gpuwm-member-provenance.v1`. Serialize object keys in ascending order, without separator spaces, without NaN/Infinity, and without the object's own top-level `label` key. A nested `parent` may retain its original label and structured ancestry. The complete string is the `GPUWM_ENSEMBLE_PROVENANCE` global attribute in each member's wrfout. The identical string is `provenance[i].label` in the ensemble request/receipt; structured fields alongside it are the same object. Aggregate NetCDF metadata retains the ordered member labels too.

Required fields are `schema`, zero-based `member`, `rung` (`source-member`, `time-lagged`, or `perturbation`), `source`, UTC `cycle` (`YYYY-MM-DDTHH`), `lag_hours`, `seed`, and `physics_arm`. Optional fields are `source_member` (the publisher's encoded selector), `physics` (ordinary run selectors), `surface` (fixed soil-moisture scale and SST offset), and `perturbation`. Missing optional fields mean that mechanism was not applied.

For uniform winds, `perturbation` contains `kind: "uniform-wind"`, `amplitude_m_s`, `applied` (the branch/application point), and `spread` (the calibration statement). This door adds `branch: {"kind":"initialized-checkpoint","model_elapsed_seconds":0}` for fill members. The member receipt's `checkpoint_branches` records the actual parent file, SHA-256, restore time and reuse status. A later checkpoint branch preserves source/cycle/member/lag ancestry and records its actual application point; it must not relabel a time-zero branch as a later forecast checkpoint. The seed and amplitude identify the deterministic wind draw; initialization receipts also record the kernel hash, axis keys and application status.

## Programmatic perturbation entry points

`LadderMember` and `RUNG_FILL` in `woof.ensemble.wofs_recipe` construct checkpoint-child provenance. Add the parent ancestry and actual branch/application description, then recompute `row["label"] = provenance_label(row)` after all changes. Labels describe execution; constructing one does not apply a perturbation.

The existing execution APIs are separate mechanisms:

| Mechanism | Entry point | Controls |
|---|---|---|
| Uniform U/V offsets | `woof.ensemble.batch_perturbation.initialize_member_winds` | `state`, `cfg`, `member_indices`, `seeds`, `phase="after_physics_before_step"`, `amplitude` in m/s |
| Soil moisture and SST | `woof.ensemble.surface_recipe.apply_surface_recipe` | `state`, `value={"kind":"surface-state", ...}`, `member_id`, `seed`, optional `domain_id` |
| SPPT, SKEBS, SPP | `woof.ensemble.stochastic_model.StochasticModelProvider.from_mapping` | `sppt`, `skebs`, `spp`, optional `spp_configs` and `wrf_seed_labels` |

For example, `StochasticModelProvider.from_mapping({"sppt": True, "skebs": True, "spp": {"pbl": 1}})` selects reference SPPT/SKEBS parameters and an SPP PBL consumer. Explicit parameter dictionaries override reference values. SPP must match a supported selected physics scheme. `woof.ensemble.stochastic_authority.configure_member_inputs(provider, inputs)` applies its declared SPP switches before driver construction and returns the selected inputs and authority receipt. `provider.bind_model(model=model, member_id=member_id, seed=seed)` attaches the full-domain runtime owners. The ordinary ensemble session uses these APIs when `EnsembleRequest.stochastic` is supplied.

These are not interchangeable one-shot callbacks: SPPT/SKEBS/SPP run at the model's stochastic timestep seams. Normal surface initialization skips advanced states, and normal stochastic resume validates the original member, seed, configuration and spectra. A warm-checkpoint launcher must explicitly own branch-time surface application and any new stochastic owner; relabelling a checkpoint does not re-key its saved stochastic state. This WoFS door's measured fill remains at model time zero.

## Products

This door enables `nwp_diagnostics = 1` by default, retains member histories and diagnostics, and generates in-run mean/spread, exceedance probability, paintball, spaghetti and postage maps. Reflectivity and total precipitation also have a probability-matched mean (PMM), with equal mean ranks sharing their matched intensities. Reductions and plots run through the parallel Rust product engine. UH uses the model's `UP_HELI_MAX` diagnostic with the ensemble product threshold 75 m² s⁻². Explicit config settings remain selectable. A rolling QPF window appears once the run has accumulated that duration; unavailable fields are listed in the receipt. A postage stamp of a member whose grid has more points than the stamp has pixels (a 3 km CONUS member in a 480 x 360 stamp) still shows an echo of a few points: a lone point that takes a colour keeps one pixel. A stamp with nothing on its colour scale carries "No values to plot".

These probabilities describe this roster's members; they are not an observation-calibrated probability forecast. Four-member validation maps therefore have probabilities in quarter-member increments.

For saved analysis checkpoints and completion-driven placement across all cards, use the [checkpoint research ensemble door](MASS-ENSEMBLE.md).

## Adaptive member count (opt-in)

An `[ensemble.adaptive]` table plans the roster for `members` (N_max) and runs it in waves. The first wave is `min_members` members and each later wave `check_every` (default 2). After each wave a stop rule, fixed in the config before the run, is evaluated on the member diagnostics the product spool already holds. Once the rule holds no further wave starts, and the products are published for the members that ran (N_used). Without the table nothing changes.

```toml
[ensemble]
members = 8
recipe = "surface-state"
base_seed = 73

[ensemble.adaptive]
min_members = 4
check_every = 2
combine = "all"   # every listed criterion must hold; "any" needs one
exceedance = { field = "rain_total", threshold = 1.0, se_max = 0.05, reduce = "max" }
mean_change_max = { temperature2 = 0.1, wind10 = 0.2 }
spread_change_max = { temperature2 = 0.1 }
```

- `exceedance`: the standard error sqrt(p(1-p)/N) of the probability that `field` passes `threshold` (`comparison` ge, gt, le or lt; default ge) must be at most `se_max`. The point values are reduced over the domain by `reduce` (`max`, the default, or `mean`).
- `mean_change_max` / `spread_change_max`: for each named product field, the domain RMS of the change in ensemble mean or spread (ddof 1) between N - `check_every` and N members must be at most the field's tolerance, in the field's product units (K, m s-1, mm).
- Every criterion takes its worst output frame and domain. Nonfinite points are ignored. A criterion that cannot be evaluated (a field no frame carries, or too few members to compare with) does not hold.
- Field names are the product fields: `temperature2`, `wind10`, `rain_total`, `qpf_1h`, `refl`, `dewpoint2` and the rest of the headline table.

A wave starts only after the previous wave has finished and been checked. The rule therefore always sees exactly members 0..N-1, whichever card finished first. Inside a wave, cards still refill their own queues. The first-member automatic native route is not used. Because seeded members draw their perturbations from `(base_seed, member)` alone, the first N members of the roster are a plain N-member ensemble with the same seed. The published products match that ensemble byte for byte, as long as member forecasts are deterministic (`WOOF_DETERMINISTIC=1`; the fast default may differ in the last bits from run to run). `ensemble-run.json` records `adaptive_members`: N_max, N_used, the rule, the wave sizes, the members not dispatched, and every check's criterion values and decision. The rule is not evaluated after the final wave: by then the whole roster has submitted, its frames have been reduced, and that check records `budget_exhausted` with no values.

Refused: rosters whose members are not exchangeable seeded draws (the `wofs`, `time-lagged`, `multi-model` and `member-roster` recipes, listed sources or trajectories, family weights or lineage records), every-step cyclone swaths, NextGen products, native member packs, posted source executions, and continuation from a restart roster.

Stopping rules bias verification if the rule watches the verified variable. Fix the rule before the run, and compare runs with different N using fair scores.

## Calibrated products (opt-in)

An `[ensemble.calibration]` table adds calibrated products to a small ensemble. It is meant for running fewer members (for example 4 instead of 8) and correcting the products statistically. Without the table nothing changes. With it, once the run's raw products are complete, each product frame is read back and a calibrated companion file, `<domain>/ensemble/calibrated/ensemble_<time>_calibrated.nc`, is written beside it. The raw product files are only read, so they are byte-identical to those of the same run without the table.

```toml
[ensemble.calibration]
# every key is optional; an empty table takes these defaults
fields = ["temperature2", "dewpoint2", "wind10"]      # Gaussian (NGR/EMOS) fields
inflation = "finite-ensemble"                         # or a number: spread * inflation
quantiles = [0.1, 0.5, 0.9]
neighbourhood_fields = ["qpf_1h", "qpf_3h", "qpf_6h", "rain_total"]
neighbourhood_km = 40.0
neighbourhood = "nmep"                                # or "nep"
# parameters_file = "ngr-parameters.json"             # written by `fit` (below)

[ensemble.calibration.parameters.temperature2]        # optional, per field
a = 0.0
b = 1.0
c = 0.0
d = 1.25
```

- **Gaussian fields.** The predictive distribution is N(a + b·mean, c + d·spread²): nonhomogeneous Gaussian regression, also called EMOS (Gneiting et al. 2005, MWR 133, 1098-1118). `spread` is the product's sample standard deviation (ddof 1). `wind10` and `gust` use the same parameters on a normal truncated at zero (Thorarinsdottir and Gneiting 2010). The file has `<field>_calibrated_mean`, `_spread`, `_probability` (at the raw product's own thresholds and comparison) and `_quantile`.
- **Where the parameters come from.** In order: the field's `parameters` table, then the `parameters_file`, then a default of a = 0, b = 1, c = 0 and d = 1 + 1/N_eff. That default is the finite-ensemble-size correction: the variance of a new draw from the distribution the N members sample is spread²·(1 + 1/N). N_eff is the member count, or 1/Σw² for weighted rosters. A numeric `inflation` sets d = inflation² instead. The defaults correct only the sampling error of a small N. They cannot correct a model's own under-dispersion, which needs parameters fitted against observations or analyses.
- **Neighbourhood fields (precipitation).** The neighbourhood maximum ensemble probability, NMEP (Schwartz and Sobash 2017, MWR 145, 3397-3418), is computed from the raw product's paintball member bits. A member counts where its event happens anywhere in the disc of radius `neighbourhood_km` (clipped to the grid); the weighted member fraction is then taken. This is the engine's GPU NMEP (`gpuwm-ensemble-neighbourhood-products.v1`) word for word, and a test checks it against that kernel. `nep` gives the neighbourhood ensemble probability instead (Schwartz et al. 2010): the point probability averaged over the disc. Both pool a small ensemble's members over the points of the disc. Written as `<field>_calibrated_nmep` / `_nep`.
- **Receipts.** `<domain>/ensemble/calibrated/calibration-manifest.json` records each frame's method, the parameters actually used, the radius in km and in grid lengths, and the SHA-256 of the raw input and calibrated output. `ensemble-run.json` records the same under `ensemble_calibration`, with the wall time. A point where the raw product is missing stays NaN.
- **Any finished product tree.** `python -m woof.ensemble.calibration apply ROOT [--options cal.toml] [--grid-spacing-m 3000]` calibrates any tree that has `ROOT/<domain>/ensemble-manifest.json`. That includes a hex `woof hex products --ensemble RUN` tree (`RUN/ensemble-products`). Without `--grid-spacing-m`, the spacing is estimated from XLAT/XLONG.
- **Fitting (experimental).** `python -m woof.ensemble.calibration fit --field temperature2=pairs.npz --out ngr-parameters.json` fits the CRPS-minimum a, b, c and d. Each npz holds matched `mean`, `spread` and `observation` arrays. The output is a `parameters_file`. woof keeps no training archive: the matched pairs (reforecasts or a rolling window against observations) are the caller's.

The calibration step is post-processing on the host. It reads a few 2-D planes per frame, so it runs with numpy and scipy whatever the backend, and it costs seconds against minutes of forecast. Calibrated maps are not drawn yet; the NetCDF products carry the values.
