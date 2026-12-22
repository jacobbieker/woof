# WDM7: native WRF conformance

The source is WRF v4.6.1 at `d66e442fccc04111067e29274c9f9eaccc3cef28`,
`phys/module_mp_wdm7.F`, distributed under WRF's public-domain statement.
`module_mp_radar.F`, `module_model_constants.F` and `libmassv.F` have the same provenance.
No external WDM tables are required.

The CUDA unit retains stock WRF rain transport, condensation limits, PLM index
updates, melting and number arithmetic. The prior modified reference arms are
retired. `GPUWM_NUMERICS=strict GPUWM_WRF_EXACT=1` selects replay numerics.
Default numerics permit FMA. Effective radii are stored in microns, matching
WRF radiation's FP32 multiplication by 1e6.

Two committed inputs were compared with the unmodified native module.
The synthetic diagnostic fixture has 91,080 output words and includes hail.
A capture from timestep two of a real native WRF forecast has 149 columns,
49 levels and a 15 second timestep, giving 110,856 output words. Both have
zero differences under strict numerics, including reflectivity and surface
precipitation. The real capture's incoming hail is zero; the synthetic hail
cases remain a separate diagnostic check.
`tests/data/oracles/wdm7/native_step2.provenance.json` records the input and
reference hashes. `tools/wdm_native_capture.py` reproduces the capture-only
instrumentation in a private pinned WRF build.

Column conformance does not establish forecast skill or whole-engine
performance. The lane evidence report records the real forecast, native and
observation maps, timings and bounded wiring checks. The registry keeps this
option at `wrf-matched-run-candidate`; it claims no independent scientific
validation.

Each CUDA thread owns one vertical column. Production launches reuse resident
scratch and CUDA preparation and finish kernels. The WDM6 translation units
are unchanged. State, IO and same-scheme nest paths carry CCN, cloud and rain
numbers, plus hail mass and hail surface accumulation.
Cross-scheme number and hail transitions remain refused pending qualification.
Native WRF reflectivity has no hail term; the port retains this behavior.

## WRF 4.8.1's rain fall loses water (finding FQ21)

`module_mp_wdm7.F:834-841` in WRF 4.8.1 caps the rain arriving at a level by
what the level above still holds, after that level has given up its own
outflow. A level that drains more than half its rain in a substep therefore
hands on less than it lost. WDM6 carries the same cap
(`docs/wdm6_oracle_known_deltas.md`, section 5). WRF 4.6.1's WDM7 has no cap
and instead creates water where the fall speed outruns the substep count.

Native WRF, column water plus surface precipitation against the start:

| columns | 4.6.1 | 4.8.1 | 4.8.1, cap corrected |
|---|---|---|---|
| the deep-column test at 64 levels, 3 calls at 60 s | closes | up to -0.18% | closes |
| the same at 256 levels | closes | up to -0.50% | closes |
| captured GFS step 283, 1 call at 60 s | +93 to +98% | -0.22 to -0.24% | closes |

`wdm7_rain_fall_conserves_water` (on in correct mode, off in exact mode,
read at `wdm7_version = "wrf_481"`) gives a level the rain the level above
gave up. WOOF's forecast launcher already limits that outflow to the rain
present, so the column closes at the surface too. The wet-growth changes of
4.8.1 stay. Tests: `tests/test_wsm_wdm_256_levels_gpu.py`.

## The outflow limit stays on in exact mode

Every WDM7 forecast limits a level's rain outflow to the rain it holds
(`WDM7_POSITIVE_RAIN_TRANSPORT`, upstream since 1.1.6), exact mode included.
WRF sizes its substeps once and refreshes the fall speeds within them, so its
outflow can exceed the rain present. The limit is kept in exact mode because
it is upstream's. An exact-mode forecast can therefore differ from WRF.
Exact mode on CUDA against native WRF (4.8.1 with its wet-growth guard
corrected, finding FQ15):

| columns | limit off | limit on, as forecasts run |
|---|---|---|
| captured GFS step 283, 1 call at 60 s | state words equal, surface rain equal to 0.001 mm | 16 of 1,078 state words differ, rain by up to 1.4e-9 kg/kg |
| storm columns, 30 min at 6 and 20 s | state words equal, surface rain equal to 0.001 mm | state equal; surface rain equal to 0.001 mm |
| storm columns, 30 min at 60 s | state words equal, surface rain equal to 0.001 mm | state equal; surface rain 36.013 mm against WRF's 36.103 mm in the heaviest column |

At `wdm7_version = "wrf_461"` the limit matters far more, because 4.6.1 has
no cap of its own. On the GFS columns native 4.6.1 reaches 1.11 kg/kg of rain,
and exact mode with the limit off equals it word for word; with the limit on
62 of 1,078 state words differ and the peak is 0.0026 kg/kg. On the storm
columns the limit changes nothing at 6 and 20 s steps; at 60 s it changes 138
of 2,200 state words by the end, and the surface rain stays equal to 0.001 mm.

`tests/test_mp_generations.py` pins the limit as on in both modes.
