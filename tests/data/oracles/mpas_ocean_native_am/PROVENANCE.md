# MPAS-Ocean v8.4.2 native analysis-member fixture

Written by MPAS-Model v8.4.2's own `ocean_model` forward mode, the same
native builds as the stream fixture (`../mpas_ocean_native/PROVENANCE.md`:
source, compiler, flags, libraries and build.sh's edits; RKIND 4's
`mpas_ocn_okubo_weiss.F` edit is outside every member run here), run by
`tools/mpas_ocean_native/make_am_fixture.py` on pb (Linux 6.12 x86_64,
glibc 2.44), 2026-12-13.

Each case runs on its mesh's init file from the stream fixture
(`../mpas_ocean_native/<mesh>/<precision>/init.nc`, pinned here by sha256)
with `namelist.ocean.forward` as the build writes it,
`config_run_duration = '00:15:00'` (three 5-minute steps) and the group's
settings. `streams.ocean` holds the mesh, input and restart streams and the
members' output streams (one file each, `filename_interval="none"`,
`reference_time="0001-01-01_00:00:00"`, `output_interval="00:05:00"`); the
forward `output` stream is not written (the stream fixture holds it).

Each `<group>/<case>/<r4|r8>/` keeps the namelist, the streams, each
member's output file byte for byte as MPAS wrote it (CDF-5; its `file_id`
and `parent_id` attributes are random per run, every word is reproducible)
and the member's text files as written. `inputs.sha256` pins every file.

## Groups

`global_stats`: `globalStats` (output stream `globalStatsOutput`:
`globalStatsAM`, `xtime`, `daysSinceStartOfSim`), with
`config_AM_globalStats_text_file` on (`analysis_members/stats_*.txt`).

| case | mesh | settings | records |
|---|---|---|---|
| `channel` | channel (72 cells) | compute `'output_interval'`, compute and write on startup | 4 (0, 5, 10, 15 min) |
| `varres` | varres (82 cells, 5 to 7 sides) | compute every 10 minutes and on startup, no write on startup | 3 (5 min: the startup words; 10 min; 15 min: the 10-minute words) |
| `channel_filter_frazil` | channel | as `channel`, with `config_use_freq_filtered_thickness` and `config_use_frazil_ice_formation` | 4 |

`weighted_averages`: `surfaceAreaWeightedAverages` (stream
`surfaceAreaWeightedAveragesOutput`) and `layerVolumeWeightedAverage`
(stream `layerVolumeWeightedAverageOutput`), each its var_struct and
`xtime`. On these planar meshes `latCell` and `lonCell` put every cell in
regions 2 and 7 only; the other five regions are empty (their minima and
maxima are gfortran's HUGE, the layer member's 1e20).

| case | mesh | settings | records |
|---|---|---|---|
| `channel` | channel | both computed `'output_interval'`, computed and written on startup; budgets off | 4 |
| `varres` | varres | both computed every 10 minutes and on startup, no write on startup; budgets off | 3 |
| `channel_budgets` | channel | as `channel`, with `config_compute_active_tracer_budgets` | 4 |

A `channel` run with the bulk forcing and the budgets on stopped in
v8.4.2's set-up (SIGSEGV, no forcing input), so no fixture case has the bulk
forcing's rows; the port reads them as the Fortran does. `ocean_model` also
sometimes crashed after `Logging complete` at exit (SIGSEGV, outputs
complete); `make_am_fixture.py` was re-run until every case exited 0.
A run with `config_use_activeTracers = .false.` (layerVolumeWeightedAverage
only) also stopped in v8.4.2's forward mode (SIGSEGV), so the member's
temperature, salinity and budget rows without activeTracers (left 0, as
v8.4.2's `associated(activeTracers)` tests) have no fixture case.

`mixed_layer_depths`: `mixedLayerDepths` (stream `mixedLayerDepthsOutput`,
its var_struct and `xtime`). The small thresholds are
`crit_temp_threshold = 1.0e-6`, `crit_dens_threshold = 1.0e-7`,
`temp_gradient_threshold = 1.0e-12` and `den_gradient_threshold = 1.0e-13`.

| case | mesh | settings | records |
|---|---|---|---|
| `channel` | channel | default thresholds, linear; computed and written on startup and every step | 4 |
| `channel_sensitive` | channel | small thresholds, linear | 4 |
| `varres_quadratic` | varres | small thresholds, quadratic; computed every 10 minutes and on startup, no write on startup | 3 |
| `channel_cubic` | channel | small thresholds, cubic | 4 |
| `channel_unreached` | channel | thresholds 1.0e3 (temperature, density) and 1.0 (both gradients): every column falls back | 4 |

The recorded words are v8.4.2's, so they carry its two mixedLayerDepths
quirks: the density-gradient fallback at the deepest filled level
(`channel_unreached`; `woof_mld_density_gradient_fallback`) and the
quadratic interpolation's reversed endpoints (`varres_quadratic`;
`woof_mld_quadratic_endpoints`). Graded in exact mode; the corrections are
tested against these cases in `test_the_mld_corrections_in_a_run`.

`time_series_stats`: `timeSeriesStatsCustom` (stream
`timeSeriesStatsCustomOutput`, file `timeSeriesStatsCustom.nc`: `xtime`,
`ssh`, `normalVelocity`, `layerThickness`, the `activeTracers` var_array,
`vertVelocityTop`, `kineticEnergyCell`, `areaCell` and `maxLevelCell`;
`restart_stream = 'none'`), run for six steps (`config_run_duration =
'00:30:00'`, the restart stream's interval likewise; 2026-12-14). MPAS
replaces each real field with a Time dimension by its buffers
(`timeCustom_<op>_<field>[_<b>]`, a var_array's per constituent) and adds the
counters, `xtime_startCustom` and `xtime_endCustom`; `areaCell` (no Time) and
`maxLevelCell` (integer) are written as they are.

| case | mesh | settings | records |
|---|---|---|---|
| `channel_avg` | channel | avg, computed every step (`'dt'`), computed and written on startup, reset every 10 minutes | 7 |
| `channel_min`, `channel_max`, `channel_sum`, `channel_sos` | channel | that operation, every step, reset every 10 minutes | 6 each |
| `varres_windows` | varres | avg, computed every 10 minutes; reference times `initial_time;0001-01-01_00:05:00`, durations `00:10:00;repeat_interval`, repeats `00:15:00;reset_interval`, resets `00:15:00;00:20:00` | 6 |
| `channel_truncated` | channel | avg, every step; duration 15, repeat 10, reset 20 minutes (v8.4.2 sets the repeat to 20) | 6 |

The recorded words carry v8.4.2's three timeSeriesStats quirks: the first
window accumulated onto the bootstrap copy (`channel_min`, `channel_max`,
`channel_sum`, `channel_sos`; `woof_time_series_stats_first_window`), the
repeat set to the reset interval (`channel_truncated`;
`woof_time_series_stats_duration_truncation`) and the stale `xtime_end` of a
window's first sample (`channel_avg` at 15 and 25 minutes;
`woof_time_series_stats_reset_xtime_end`). Graded in exact mode; the
corrections are tested against these cases in
`test_the_time_series_stats_corrections_in_a_run`.

`transect_transport`: `transectTransport` (stream `transectTransportOutput`,
file `transectTransport.nc`: `xtime`, `transectVolumeTransport`,
`transectVolumeTransportZ`), 2026-12-20. Its masks, signs and group come from
an input stream `transects` (`transects.nc`, written by
`make_am_fixture.py` and kept in each case: one transect and one group, as
v8.4.2's Registry fixes `nTransects`, `nTransectGroups` and
`maxTransectsInGroup` to 1; the edges across the mesh's middle whose normal
has an x part, |cos angleEdge| > 0.4, within a quarter of their dcEdge of the
middle edge column, signed as that part; CDF-2). The stream lists
`transectEdgeMasks`, `transectEdgeMaskSigns`, `nTransectsInGroup` and
`transectsInGroup`, not the var_struct: v8.4.2's SMIOL cannot read its 1-d
text fields (`transectNames`, `transectGroupNames`; "1-d char variables not
yet implemented in SMIOL", then SIGSEGV), so the group names stay blank and
`config_AM_transectTransport_transect_group = ''` (with the default `'all'`
no group matches and v8.4.2 reads an unset group index: SIGSEGV; both were
run and stopped).

| case | mesh | settings | records |
|---|---|---|---|
| `channel` | channel (6 edges at RKIND 4; 17 at RKIND 8, whose xEdge rounding puts slanted edges just inside the band, both signs) | computed and written on startup and every step | 4 |
| `varres` | varres (20 edges, both signs) | computed every 10 minutes and on startup, no write on startup | 3 |
| `channel_skipped` | channel | every mask 0: the transect is skipped, its sums 0 | 4 |
