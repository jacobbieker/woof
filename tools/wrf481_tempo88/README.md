# WRF 4.8.1 TEMPO (mp_physics = 88) against woof's WRF door

Native WRF 4.8.1 (scalar build, serial) with `mp_physics = 88` on the dycore confirm case
(`tools/wrf481_dycore_confirm`: real 101x81x50, 9 km, dt 45 s, 2026-11-07 00Z, other physics off),
against woof importing the same namelist and real.exe pair through the WRF-input door.

Variants (namelist `&physics`): `a00` (`tempo_aerosolaware = 0, tempo_hailaware = 0`, WRF's default),
`a01` (hail-aware only), each 3600 s with history every 900 s, and `s00` (= a00, 450 s, history every
step). The met_em files carry no aerosol climatology, so real.exe refuses `tempo_aerosolaware = 1`
(`wif_input_opt=0 but mp_physics=28, 29, or 88`); the aerosol-aware column is covered by the column
oracle instead (`tools/tempo_ref/oracle/build_reference_v305.sh`).

## Run

1. Native, in `wrf-oracle:u2404`: real.exe and wrf.exe of `WRF-4.8.1-scalar` with each namelist and
   TEMPO's four tables linked into the run directory (one process each: the scalar build is serial).
2. woof, strict numerics: `GPUWM_WRF_EXACT=1 python replay_tempo.py ENGINE HANDOFF WORK`.
3. `python compare_tempo.py NATIVE_WRFOUT WORK/out OUT.json STEP_S`.

## Result (aero, RTX 3070, sm_86)

The dycore and the TEMPO column are each word-exact on their own (dycore confirm; TEMPO 881614f
column oracle, both switches on and off).  The coupled runs are not, because WRF 4.8.1 runs these
switches through undefined behaviour (see `woof.config.WRF48_SWITCH_OFF_EXACT_REFUSAL`): every absent
optional TEMPO argument aliases scalar slot 1, so wrf.exe's TEMPO runs a prognostic cloud number that
starts at zero (TEMPO's floor) where the documented non-aware column holds 100 cm-3.

- `s00`, per step: after one step T differs in 9,715 of 392,000 words, by at most 1.6e-7 of the
  field's range; QCLOUD by 7.9e-4.  wrf.exe forms rain in 66 cells at step 4 from about 0.013 g/kg of
  cloud; woof forms none, and by step 10 QCLOUD differs by 42 % of its maximum.
- `a00`, 1 h: summed RAINNC 11.86 mm in wrf.exe (at most 0.166 mm) and 0 in woof; QCLOUD summed
  0.029 against 0.124; T within 0.43 K (0.22 % of the field's range), U within 0.24 m/s.
- `a01`: woof's sums equal a00's (no graupel forms on this case, so the hail switch moves nothing);
  wrf.exe's differ from a00's by under 1e-4 relative.

Exact mode therefore refuses `mp_physics = 88` with either switch off, and this harness lifts that
refusal to measure the documented column.
