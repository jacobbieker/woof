# Fire suppression

`fire_suppression = "plan.toml"` in `[fire]` or a fire domain's table adds firefighting to the coupled
WRF-SFIRE model (`ifire = 2`). It works the same way in `woof fire-ideal`, in real cases (`woof go` /
`woof sim` with `fire_static`) and in `woof run --wrfinput`. With no plan, nothing is built and fire results
are byte-identical to a run without the key. A plan file with nothing in it is refused. Exact mode (`physics.mode = "exact"`, or a strict
`GPUWM_WRF_EXACT` process) refuses a plan, because upstream WRF-SFIRE has no suppression equivalent. Hex
runs refuse it along with every other fire key.

The plan follows the ignition conventions:

* times are model seconds, on the clock of `fire_ignition_start_timeN`;
* points are metres on the metric fire grid (`coordinates = "xy"`, the default) or longitude/latitude
  (`coordinates = "lonlat"`, which needs geographic fire coordinates, FXLONG/FXLAT);
* distances use the metre-per-unit factors that WRF's ignition uses.

A relative path resolves beside the config.

```toml
schema = "woof-fire-suppression-v1"
coordinates = "xy"

[[line]]                     # a control line along a polyline
name = "road"
kind = "road"                # handline | dozer | road | fuelbreak
points = [[3000, 0], [3000, 6000]]
width_m = 6.0                # physical width; defaults: handline 0.6, dozer 4, road 6, fuelbreak required
start_time = 0.0             # the line exists from this time
breach = "wilson"            # wilson | intensity | never; defaults: handline/dozer intensity, road/fuelbreak wilson
breach_probability = 0.5     # wilson: breach where P(breach) exceeds this
trees_within_20m = false     # wilson: trees or shrubs near the break (stands in for spotting)
hold_intensity_kw_m = 346.0  # intensity: breach above this; defaults handline 346, dozer 1730
burnout = false              # fire out the fuel on the fire side of the line
burnout_side = "left"        # side of the path direction that faces the fire
burnout_offset_m = 30.0
burnout_start_time = 0.0     # defaults to start_time; firing runs along the path to burnout_end_time
burnout_end_time = 0.0
burnout_ros = 0.05           # WRF ignition spread rate of the firing line, m/s

[[treatment]]                # a fuel treatment: new fuel category inside a polygon
name = "thinning"
polygon = [[0, 0], [500, 0], [500, 500], [0, 500]]
fuel_cat = 8                 # any WRF fuel number; 14 = no fuel
start_time = 0.0

[[drop]]                     # an aerial drop
name = "tanker1"
agent = "retardant"          # retardant | water | foam | gel
time = 1800.0                # model seconds; applied all at once
points = [[2000, 1000], [2000, 1500]]   # a drop line, buffered by width_m ...
width_m = 30.0
# polygon = [[...], ...]     # ... or a polygon
gallons = 3000.0             # or coverage_gpc = 4.0 (US gallons per 100 ft^2)
required_gpc = 0.0           # retardant: coverage the fuel needs; 0 = from the fuel model
hold_intensity_kw_m = 1730.0 # retardant at full coverage: breach above this
interception = 1.0           # water/foam/gel: fraction reaching the surface fuel
lifetime_s = 3600.0          # water/foam/gel: drying e-folding time

[[resource]]                 # a resource building a line from an anchor
name = "dozer1"
type = "dozer_type1"         # crew_type1 | crew_type2 | engine | dozer_type1 | dozer_type2 | dozer_type3
arrive = 900.0               # model seconds
points = [[2400, 0], [2400, 1800]]   # first point is the anchor; the line grows along the path
count = 1                    # units working together; their rates add
persons = 3                  # engine crew size (1-5+)
method = "direct"            # crews: direct | indirect
# width_m, breach, breach_probability, trees_within_20m, hold_intensity_kw_m as for [[line]]
pause_flame_m = 2.4          # no progress while flames near the build head are longer than this
rate_ch_h = 0.0              # override the table rate (chains per hour per unit); 0 = NWCG table
```

## What it does to the model

No level-set kernel changes. Every effect goes through the per-node fields that WRF's rate of spread
already reads.

* **Control lines.** Fire-grid nodes within `max(width/2, 0.75 max(dx, dy))` of the line take `r_0 = 0`
  and `ischap = 0` in the parameters the level set reads. WRF's spread rate there is then 0, because its
  base, wind and slope terms are all proportional to `r_0` and the Clark chaparral branch is off. The
  fuel is left in place. A hand line is subgrid: a 0.6 m line does not clear a 30 m cell. The
  0.75-cell floor keeps an oblique line closed against the level set's axis-wise stencils.
* **Breaching.** After each step's flame-length pass, an unbreached line node takes the largest fireline
  intensity (WRF's `FLINEINT`, kW/m) of the actively burning nodes next to it, 3 by 3. If that exceeds
  the node's threshold, the node is released for good and keeps its breach time.
  * `wilson`: Wilson (1988) gives the breach probability of a grass fire, with I in kW/m and w in m:
    `P = 1/(1 + exp(-(1.36 + 0.00036 I - 0.99 w)))`. With trees within 20 m, 0.99 becomes 0.38.
    It is applied deterministically: the line breaches where `P > breach_probability`.
  * `intensity`: the line breaches where I exceeds `hold_intensity_kw_m`. The defaults are the Andrews &
    Rothermel (1982) suppression limits: 346 kW/m for hand crews (1.2 m flames), 1730 kW/m for dozers,
    engines and retardant aircraft (2.4 m flames).
  * WRF's firebrand model is diagnostic and never ignites the fire, so spotting across a line is not
    modelled beyond Wilson's trees variant.
* **Treatments** reassign the fuel category at their start time and recompute WRF's fuel parameters.
  Spread, heat release, moisture weighting and smoke follow the new category.
* **Aerial drops** land at their time, all at once, on the nodes of the footprint. The coverage level C in
  US gallons per 100 ft² (gpc) is `coverage_gpc`, or `gallons` over the footprint area (line length times
  width plus the round ends, or the polygon's area). Repeated drops add up.
  * **Long-term retardant** multiplies WRF's `r_0` by `1 - min(1, C/C_req)`. `C_req` is the coverage level
    the fuel model needs, from the USFS drop guide's Table 1 by Anderson model: 1, 3, 3, 6, 3, 4, 4, 2, 3, 4,
    3, 6, 8 gpc for FM1–13. Scott & Burgan numbers take the level of their family: GR 1–2, GS 3, SH 4,
    TU 4, TL 2, SB 6. Set `required_gpc` to override. At full coverage the node becomes a barrier that
    breaches above `hold_intensity_kw_m` (default 1730 kW/m, Andrews & Rothermel's limit for retardant
    aircraft), by the same rule as the lines; a breached node spreads again at its unretarded rate. The
    barrier does not wear off: long-term retardant works by its salts and stays effective after its water
    dries.
  * **Water, foam and gel** add fuel moisture `dfmc = interception × 0.4074 C / FGIP`. Here 0.4074 kg/m² is
    one gpc of water and FGIP is WRF's surface fuel load. The added moisture is capped at 2.0 (200 % of dry
    mass) and dries as `exp(-t/lifetime_s)`. WRF's fuel parameters are recomputed at the wetted moisture
    every 60 s of model time, and at once whenever the model refreshes its own fuel parameters (the
    fuel-moisture model, a fuel treatment). Overlapping drops add their moisture; the node then dries at the
    lifetime of the latest drop. Spread is damped through WRF's own moisture function and stops above the
    fuel's extinction moisture. The heat release at the current moisture puts more latent heat into the
    atmosphere. The default lifetimes are assumptions, so set them per drop:
    * water: 3600 s, WRF's 1-h fuel time lag;
    * foam: 5400 s;
    * gel: 14400 s.
  * Retardant's factor scales WRF's spread rate before its 6 m/s cap. Clark's chaparral rate (Anderson 4
    in WRF's table) reads neither `r_0` nor moisture. On chaparral, only a full-coverage retardant barrier
    acts; partial coverage and water do nothing there.
* **Line-building resources** build a control line along their path from its first point (the anchor),
  starting at `arrive`. Every 60 s of model time, each resource checks its build head, the path point it
  has reached. The checks are host decisions on one gathered device read; the first time a resource
  arrives, the fine-grid coordinates are read to the host once to map its path to grid nodes.
  Work is credited from `arrive` itself, not from the first check after it.
  * The fire has burnt the head node: the resource is **overrun** and stops. What it built stays.
  * WRF's flame length within two cells of the head exceeds `pause_flame_m`: it **pauses**. The default is
    1.2 m for crews and 2.4 m for engines and dozers, the Andrews & Rothermel working limits.
  * Otherwise it adds the production rate times the time since the last check, and rasterises the new
    stretch as a line of its kind. Crews and engines build a hand line that breaches above 346 kW/m (crews)
    or 1730 kW/m (engines); dozers build a dozer line breaching above 1730 kW/m.

  Rates come from the NWCG fireline production rate tables (2021, from PMS 210), applied to the fuel model
  under the head:
  * 20-person crews, sustained, Type 1 and Type 2, direct or indirect: Broyles (2011) for FM1–6 and FM8–10,
    and pre-1980 rates for FM7 and FM11–13;
  * initial-action engine crews by crew size;
  * single-pass dozers by type, at the middle of each table range, with slope class and up or down from
    the terrain gradient along the path. Above 74 % a dozer builds nothing: it is **stalled** there and
    stops for good.

  Scott & Burgan numbers take the rate of their Anderson analogue: GR1–2 → 1, GR3–9 → 3, GS → 2, SH → 5,
  TU → 10, TL → 8, SB1 → 11, SB2 → 12, SB3–4 → 13. Non-burnable cells take the short-grass rate.
  Crew rates have no slope term. Units with `count > 1` add their rates on one line.
* **Burnouts** are WRF ignition lines along the fire side of the control line, offset by
  `burnout_offset_m` and fired through the native ignition routine. They are not limited to WRF's 5
  ignition lines.
* **Coupling.** A held line or a treated area burns less, so less sensible and latent heat goes to the
  atmosphere and less smoke is emitted. The plume weakens consistently.

Lines, breaching and treatments are device array operations with no atomics and no per-step host reads.
Burnouts use WRF's ignition routine, whose atomics only count the ignited nodes. Runs are deterministic on
CUDA and on Metal, but not bit-identical across the two backends. Restarts carry the suppression fields
(`supp_*` in the fire state) and the plan identity; a restart with a different plan, or without one, is
refused.

## What-if runs

`woof fire-whatif scenarios.toml --outdir DIR` runs the case with no plan (the baseline) and with each
scenario's plan, as independent runs of the same route. It then compares every run with the baseline.

```toml
schema = "woof-fire-whatif-v1"
config = "case.toml"           # the woof config of the fire case (ifire = 2)
route = "fire-ideal"           # fire-ideal | go
sounding = "input_sounding"    # fire-ideal: default <config dir>/input_sounding
# input_directory = "."        # fire-ideal: default the config's directory
# extra_args = []             # appended to the route's command; go always gets --products none first
coordinates = "xy"             # default for inline plans

[budget]                       # optional caps per scenario; keys: resource types and <agent>_gallons
dozer_type1 = 2                # resource units by type
crew_type1 = 3
retardant_gallons = 6000.0     # drop gallons by agent (coverage_gpc drops count footprint x coverage)

[[scenario]]
name = "road-early"
plan = "road.toml"             # a plan file ...

[[scenario]]
name = "two-dozers"
[[scenario.resource]]          # ... or the plan inline: line, treatment, drop, resource
type = "dozer_type1"
count = 2
arrive = 600.0
points = [[2400, 0], [2400, 1800]]
```

Every run gets its own directory with:

* `config.toml`: the case config, with relative input files anchored and `fire_suppression` set;
* `plan.toml`, for an inline plan;
* `run.log`;
* `whatif-run.json`, once the run succeeds. It records a SHA-256 of the run's config, plan and command;
  a run whose marker matches is not run again unless you pass `--rerun`, and one whose inputs changed
  runs again.

`--prepare-only` writes and checks everything without running. Plans are parsed and budgets checked up
front, so a bad scenario stops the batch before any GPU time is spent. `--compare-only` recomputes the
comparison from runs already on disk; a run with no marker for its current inputs is reported as an error,
not compared. The comparison reads the last history of each run and writes two
files.

`whatif.json` holds, per scenario:

* per frame: burnt area, sensible and latent fire heat release (W), and the `FIRE_SMOKE` sum;
* at the end:
  * burnt area, area saved and area added relative to the baseline, and the fraction of the baseline
    burnt;
  * time-integrated heat release (J);
  * mean and largest arrival delay (`TIGN_G`) on nodes both runs burnt;
  * barrier nodes, breached nodes, whether the fire reached the barrier (burnt nodes on or next to it),
    whether it held (`held` is null and the summary says "untested" when the fire never reached it), and
    the first breach time.

`whatif.nc` holds, per scenario, the final burnt mask, the arrival time, the barrier mask and the breach
time.

Runs with a plan add two fire-grid history fields: `FIRE_SUPP_MASK` (1 on barrier nodes, from lines,
resources and full-coverage retardant) and `FIRE_SUPP_BREACH_T` (breach time in seconds, -1 where
unbreached). Runs without a plan write no new fields.

## Limits

* Breaching uses WRF's grid-scale fireline intensity, so it depends on resolution like the intensity does.
* Wilson's model was fitted to grass fires. For forest, the trees variant is its spotting proxy.
* A fire grid split across devices (ranked SFIRE) or across streamed tiles refuses a plan for now.
* On a geographic fire grid, positions are float32 longitude and latitude, good to about a metre. Every line
  blocks at least the 0.75-cell floor, so a 0.6 m hand line is as wide as the floor makes it.
* A restart needs the same parsed plan. Reformatting the plan file is fine; changing a value is refused.
* A drop lands as a uniform coverage over its footprint. Pattern shape, drift and canopy interception are
  not modelled; `interception` is the knob for the last.
* Resources progress in 60 s steps and follow a fixed path. They do not choose tactics, move between
  lines, take breaks or end shifts. Write each assignment as its own resource with its own arrival.
* Drop-guide coverage levels other than FM2, FM4, FM5 and FM11 are the commonly published values, not
  re-checked against the guide's own table.

## Sources

* Andrews, P.L. & Rothermel, R.C. (1982). *Charts for interpreting wildland fire behavior characteristics.*
  USDA Forest Service GTR INT-131.
* Wilson, A.A.G. (1988). Width of firebreak that is necessary to stop grass fires: some field experiments.
  *Can. J. For. Res.* 18:682-687, doi:10.1139/x88-104. The coefficients are as quoted in Hogland et al.
  (2022), *Fire* 5(3):78.
* Swedosh, W., et al. (2021). Incorporating directionality in the modelling of firebreaks. MODSIM 2021:
  the deterministic P > 0.5 use of Wilson's model.
* NWCG (2021), *Fire Line Production Rate Tables* (from PMS 210); Broyles, G. (2011), *Fireline production
  rates*, USDA FS SDTDC Tech Tip 1151-1805P.
* USDA Forest Service, *Aerial Delivery of Retardant and Water: Drop Guides*, Table 1 (coverage levels by
  fuel model).
* Finney, M.A. (2001), *For. Sci.* 47:219-228, and Scott, J.H. & Burgan, R.E. (2005), GTR RMRS-153: fuel
  treatments as fuel-model reassignment.
