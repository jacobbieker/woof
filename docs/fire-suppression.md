# Fire suppression

`fire_suppression = "plan.toml"` in `[fire]` or a fire domain's table adds firefighting to the coupled
WRF-SFIRE model (`ifire = 2`). It works the same way in `woof fire-ideal`, in real cases (`woof go` /
`woof sim` with `fire_static`) and in `woof run --wrfinput`. With no plan, nothing is built and fire results
are byte-identical to a run without the key. Exact mode (`physics.mode = "exact"`, or a strict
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

## Limits

* Breaching uses WRF's grid-scale fireline intensity, so it depends on resolution like the intensity does.
* Wilson's model was fitted to grass fires. For forest, the trees variant is its spotting proxy.
* A fire grid split across devices (ranked SFIRE) or across streamed tiles refuses a plan for now.
* On a geographic fire grid, positions are float32 longitude and latitude, good to about a metre. Every line
  blocks at least the 0.75-cell floor, so a 0.6 m hand line is as wide as the floor makes it.
* A restart needs the same parsed plan. Reformatting the plan file is fine; changing a value is refused.

## Sources

* Andrews, P.L. & Rothermel, R.C. (1982). *Charts for interpreting wildland fire behavior characteristics.*
  USDA Forest Service GTR INT-131.
* Wilson, A.A.G. (1988). Width of firebreak that is necessary to stop grass fires: some field experiments.
  *Can. J. For. Res.* 18:682-687, doi:10.1139/x88-104. The coefficients are as quoted in Hogland et al.
  (2022), *Fire* 5(3):78.
* Swedosh, W., et al. (2021). Incorporating directionality in the modelling of firebreaks. MODSIM 2021:
  the deterministic P > 0.5 use of Wilson's model.
* Finney, M.A. (2001), *For. Sci.* 47:219-228, and Scott, J.H. & Burgan, R.E. (2005), GTR RMRS-153: fuel
  treatments as fuel-model reassignment.
