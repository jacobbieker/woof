# Solar calculation references and terms

The Rust implementation uses the public equations below. It does not call pvlib.
The pvlib BSD notice is included for its equation implementations consulted during
implementation. No restrictive library or observation dataset is a dependency.

- PVWatts v5 DC and inverter equations (8-11): https://pvwatts.nrel.gov/downloads/pvwattsv5.pdf . Equation-based implementation; no source copied from the report. Uses Faiman temperature and isotropic POA, explicitly recorded in every receipt, rather than claiming full PVWatts software equivalence.
- Erbs hourly decomposition and isotropic transposition: https://raw.githubusercontent.com/pvlib/pvlib-python/main/pvlib/irradiance.py . BSD-3-Clause; licence at https://raw.githubusercontent.com/pvlib/pvlib-python/main/LICENSE . "Redistribution and use in source and binary forms, with or without modification". Full notice: solar-pvlib-BSD-3-Clause.txt.
- Single-axis backtracking equations (level cross-axis terrain) and axis convention: https://raw.githubusercontent.com/pvlib/pvlib-python/main/pvlib/tracking.py . Same BSD-3-Clause notice.
- PVWatts inverter equation implementation reference: https://raw.githubusercontent.com/pvlib/pvlib-python/main/pvlib/inverter.py . Same BSD-3-Clause notice.
- Faiman thermal equation and default coefficients: https://raw.githubusercontent.com/pvlib/pvlib-python/main/pvlib/temperature.py . Same BSD-3-Clause notice. The row exposes the coefficients. This is a module-temperature estimate used as cell temperature, rather than Fuentes thermal inertia.
- Haurwitz empirical clear-sky GHI: https://raw.githubusercontent.com/pvlib/pvlib-python/main/pvlib/clearsky.py . Same BSD-3-Clause notice. It does not account for measured aerosol or water vapour.
- NOAA UTC solar position equations: https://gml.noaa.gov/grad/solcalc/solareqns.PDF . NOAA government information, public domain under https://gml.noaa.gov/about/disclaimer.html . "The information on government servers are in the public domain".
- NOAA SURFRAD and SOLRAD data, acknowledged in each acquisition receipt: https://gml.noaa.gov/about/disclaimer.html . Same public-domain terms. Data retain their provenance and are not presented as official model output. Formats: https://gml.noaa.gov/grad/surfrad/ and https://gml.noaa.gov/aftp/data/radiation/solrad/README_SOLRAD.txt . Post-2015 one-minute rows are the defaults; QC=0 only, missing records remain missing.

The real-size verification replay uses public NOAA forecast messages acquired
from the NOAA NODD bucket, not third-party forecast code. Terms at
https://registry.opendata.aws/noaa-hrrr-pds/ say: "NOAA data disseminated through NODD are open to the public and can be used as desired."
NOAA attribution is retained in the acquisition receipt; derived solar output
is identified as a calculation and does not imply NOAA endorsement.

- NREL National Solar Radiation Database (NSRDB), read by `woof solar nsrdb` from the public Icechunk store at https://data.source.coop/bkr/nsrdb/ (virtual references into s3://nrel-pds-nsrdb/). Data are public NREL data, open on the AWS Open Data registry (https://registry.opendata.aws/nrel-pds-nsrdb/); attribution: "National Solar Radiation Database (NSRDB), National Renewable Energy Laboratory, Alliance for Sustainable Energy, LLC". Reference: Sengupta et al. 2018, doi:10.1016/j.rser.2018.03.003. No NSRDB data or code are redistributed in this repository; the fetched series carry their source in the `source` attribute.

## woof.solarfarm.pv: pvlib 0.13.1 transcriptions (Python)

`woof/solarfarm/pv.py` transcribes the NumPy code paths of the pvlib-python
0.13.1 functions below (pandas containers dropped, operation order kept so the
float64 words match; tests/test_solar_pv.py checks them against pvlib 0.13.1
fixtures). pvlib is not a woof dependency. Source:
https://github.com/pvlib/pvlib-python/tree/v0.13.1 , BSD-3-Clause, Copyright (c)
2023 pvlib python Contributors, (c) 2014 PVLIB python Development Team, (c) 2013 Sandia
National Laboratories; full notice: solar-pvlib-BSD-3-Clause.txt.

- `solarposition`: `ephemeris`, `_calculate_simple_day_angle`.
- `irradiance`: `get_extra_radiation` (spencer), `clearsky_index`, `clearness_index`, `erbs`,
  `aoi_projection`, `aoi`, `beam_component`, `get_ground_diffuse`, `isotropic`, `haydavies`,
  `perez` (with the `allsitescomposite1990` rows of `_get_perez_coefficients`), `poa_components`,
  `get_sky_diffuse`, `get_total_irradiance`.
- `atmosphere`: `get_relative_airmass` (kastenyoung1989).
- `iam`: `physical`, `ashrae`, `martin_ruiz`, `martin_ruiz_diffuse`.
- `temperature`: `TEMPERATURE_MODEL_PARAMETERS`, `sapm_module`, `sapm_cell_from_module`, `sapm_cell`,
  `faiman`, `pvsyst_cell`.
- `pvsystem`: `pvwatts_dc`, `pvwatts_losses`, `calcparams_desoto`, `calcparams_cec`, `singlediode`
  (lambertw); `singlediode`: `_lambertw`, `_lambertw_i_from_v`, `_lambertw_v_from_i`, `_pwr_optfcn`;
  `tools`: `cosd`, `sind`, `tand`, `asind`, `acosd`, `_golden_sect_DataFrame`.
- `inverter`: `pvwatts`.
- `tracking`: `singleaxis`, `calc_surface_orientation`, `calc_axis_tilt`, `calc_cross_axis_tilt`
  (`_calc_tracker_norm`, `_calc_beta_c`).
- `shading`: `masking_angle`, `masking_angle_passias`, `sky_diffuse_passias`,
  `projected_solar_zenith_angle`, `shaded_fraction1d`.
- `bifacial.infinite_sheds`: `get_irradiance`, `get_irradiance_poa`, `_poa_ground_shadows`,
  `_poa_sky_diffuse_pv`, `_poa_ground_pv`, `_shaded_fraction`, `_backside`; `bifacial.utils`:
  `_solar_projection_tangent`, `_unshaded_ground_fraction`, `vf_ground_sky_2d`,
  `vf_ground_sky_2d_integ`, `_vf_poly`, `vf_row_sky_2d`, `vf_row_sky_2d_integ`, `vf_row_ground_2d`,
  `vf_row_ground_2d_integ`.
- `snow`: `fully_covered_nrel`, `coverage_nrel`, `dc_loss_nrel`, `loss_townsend`
  (`_time_delta_in_hours`, `_townsend_effective_snow`).

Also transcribed: scipy 1.18 `integrate.trapezoid` (the 1-D-x path pvlib calls; BSD-3-Clause,
scipy is already a woof dependency) and the Kahan-compensated group cumulative sum of pandas'
`groupby(...).cumsum()` (BSD-3-Clause) that `snow.coverage_nrel` relies on. `singlediode` calls
`scipy.special.lambertw` at run time. The two CEC module rows in `CEC_MODULES`
(Canadian Solar CS6K-275M, CS6U-330M) are values from the SAM CEC module library
(sam-library-cec-modules-2019-03-05.csv) bundled with pvlib 0.13.1: the public California Energy
Commission listing, distributed with pvlib under BSD-3-Clause.
