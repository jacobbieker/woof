# E3SM v3.2.0 ocean albedo (seq_flux_ocnalb_mct) oracle

The non-orbital cases were written by `tools/e3sm_coupler_oracle/build.sh`
and `tools/e3sm_coupler_oracle/make_fixture.py --oracle ocnalb` on pb (Linux
6.12 x86_64, glibc 2.44), 2026-11-21. The orbital cases were added on a Mac
(Darwin 25.5 arm64, 2026-12-21) with the same scripts: see "Orbital cases".
Rebuilding every case there reproduced the 12 earlier cases' outputs,
aborts and input digests byte for byte (they use no libm).

- E3SM source: github.com/E3SM-Project/E3SM tag v3.2.0, commit
  `648b167b7f95267a159a9fdee25faf604c2bfc4f`, byte-unmodified:
  `driver-mct/main/seq_flux_mct.F90` (`seq_flux_ocnalb_mct`, cut verbatim
  from its `subroutine` line to its `end subroutine` line, lines 795-973,
  into the same module as the atmosphere-ocean flux's oracle, with the
  host module's public line 28 and a harness setter for the namelist's
  `seq_flux_mct_albdif` and `seq_flux_mct_albdir`).
- MCT at `82b0071e69d14330b75d23b0bc68543ebea9aadc`, byte-unmodified, built
  with `--enable-mpiserial` (one task).
- build.sh checks `tools/e3sm_coupler_oracle/SOURCES.sha256` for both trees.
- `share/util/shr_orb_mod.F90` (`shr_orb_decl`, `shr_orb_cosz`, the
  whole module), `share/util/shr_const_mod.F90` and `shr_kind_mod.F90`,
  byte-unmodified (all in `SOURCES.sha256`).
- `flux_standins_base.F90` holds the rest, with no arithmetic:
  `shr_sys_abort` (stops with status 7), `shr_log_mod`'s level and unit,
  `seq_infodata_mod`'s `flux_albav`, `nextsw_cday` and orbital parameters
  and `component_type_mod` (the ocean's domain on the flux grid).
- Compiler: pb: GNU Fortran (conda-forge gcc 16.2.0-7) 16.2.0 (`mpas-oracle`
  pixi environment); Mac: GNU Fortran (Homebrew GCC 16.2.0) 16.2.0. Both
  `-O0 -ffp-contract=off`, real(r8). build.sh checks the cut for fused
  multiply-adds (none) and its libm calls: `seq_flux_cut.o`'s only one is
  `pow` (`cosz**1.7`), `shr_orb_mod.o`'s are sin, cos, asin, acos, atan and
  tan (the albedo reaches sin, cos and asin).
- Driver: `run_flux_ocnalb.F90`. It reads `flux_albav`, the namelist's
  albedos, the flux grid's domain (`lat:lon:hgt` and its other fields), a2x,
  the fractions and xao; then per call `nextsw_cday` and the vectors (the
  domain on the first call only); calls `seq_flux_ocnalb_mct`; and writes
  xao and the fractions. E3SM's and MCT's stops go to the standard error.

Inputs are libm-free (numpy's generator, multiplies and adds, and fixed
literals), so every host builds the same bytes.

## Orbital cases

The orbital branch (no `flux_albav`, `nextsw_cday >= -0.5`) calls glibc's
sin, cos and asin (`shr_orb_decl`, `shr_orb_cosz`) and pow (`cosz**1.7`).
The stream carries the orbit (`orb_eccen`, `orb_mvelpp`, `orb_lambm0`,
`orb_obliqr`) when bit 1 of its first flag is set (the older cases' bytes are
unchanged); the domain's `lat` and `lon` (degrees) are its first two fields.

How the Mac build got glibc's words. Apple's libm differs from glibc 2.39 on
about 4 % of sin, cos and asin arguments (2e6 random arguments: sin 74611,
cos 90201, asin 101406), so `build.sh` links `run_flux_ocnalb` (and a probe)
with `tools/e3sm_coupler_oracle/glibc_trig_host.cpp` on any host whose libm
is not glibc (`getconf GNU_LIBC_VERSION` fails). It defines `sin`, `cos`,
`asin` and `pow` from the repository's transcriptions, compiled for the host
through `woof/backend/host/cuda_host_shim.h` (`c++ -c -O0 -ffp-contract=off
-std=c++17`): `tools/glibc239_libm_gpu/glibc239_trig_flt64.cuh` (glibc
2.39's IBM sin/cos/asin, verified equal to glibc 2.39 and 2.44 on the
arguments the albedo reaches: below 105414350 in magnitude, and
`verification.log`) and `woof/core/kernels/glibc_flt64.cuh` (`glibc_pow`,
Arm optimized-routines = glibc's pow words, MIT). gfortran's calls bind to
those at link time (`nm`: `_sin`, `_cos`, `_pow`, `_asin` undefined in the
objects, defined in the executable). `build.sh` then runs
`probe_glibc_trig` on arguments where Apple's libm differs and stops unless
its words equal `glibc_trig_probe.expected` (glibc's): sin(-2.2040142060146204)
= -0x1.9cbcbf6ffed7dp-1 (Apple: ...d7cp-1), cos(-0.85980855263532252) =
0x1.4e1f4c91b1dbfp-1 (Apple: ...dbep-1), asin(-0.92312369864367438) =
-0x1.2d16a60f6deedp+0 (Apple: ...deeep+0). A Linux glibc host takes the
same libm calls from glibc itself and gives the same words (the expected
file is checked there too). `floor` is exact on every libm. The Mac build
also needs `-Wno-error=implicit-function-declaration` for Apple clang on
MCT's mpi-serial C (build.sh adds it). The orbit parameters and the
argument bytes, not the host, decide the words.

| case | what it covers |
|---|---|
| `orbital_present` (256 points; 7 calls: cday -0.5, 0, 79.5, 80.5, 172.375, 266.08..., 355.99999999) | E3SM's present-day orbit (eccen 0.016715, mvelpp 4.938, lambm0 -0.0327, obliqr 0.409093), lat uniform in [-90, 90], lon in [0, 360); day and night side (about half each) |
| `orbital_other_orbit` (256; 6 calls, fractional days) | eccen 0.0527, mvelpp 2.0, lambm0 0.5, obliqr 0.4323 |
| `orbital_cday_edges` (256; -0.5, the double above it, 365.25, 1e-300, 730.5) | the branch's edge (>= -0.5) and days past a year |
| `orbital_terminator` (64; 2 calls at cday 100.25) | points where cosz crosses 0 (+/- 1e-9 and 1e-5 rad at 6 latitudes, either side of the sunrise and sunset meridians) and the poles |
| `orbital_edge_points` (30; cday 0, 100.25, 200.5) | latitudes -90, -45, -0, 0, 45, 90 by longitudes 0, 90, 180, 270, 360 |
| `orbital_circular_untilted` | eccen 0 and obliqr 0: delta = asin(0) |
| `orbital_albdif_zero` | albdif = albdir = 0 (the lit side's diffuse albedos 0) |
| `orbital_without_ifrad` (abort) | MCT stopping on a missing `ifrad` after the albedos are written (update_alb) |

## Cases

Every call runs on 64 points (seed per case): no sunlight as -0 (points 2,
3) and +0 (4); `So_anidr` exactly 1 (5, 9: the dark side), the doubles
either side of 1 (6, 7) and `So_anidr`/`So_anidf` 0 (8); `ifrac` -0 and
`ofrac` +0 (10). The shortwave bands and xao's albedos sit among other
fields, out of the lookups' order.

| case | switches | what it covers |
|---|---|---|
| `albav` | flux_albav, 2 calls (cday -1, 120.25) | the namelist's albedos, `ifrad`/`ofrad` copied; no orbital branch with flux_albav |
| `albav_zero_albedos` | flux_albav, albdif +0, albdir -0 | -0 passes the `< 0` check and is written |
| `computed` | 3 calls (cday -1, -1, -3) | the net shortwave, the dark side, the fractions untouched |
| `computed_cday_below_half` | cday the double below -0.5 | the orbital branch's edge, not taken |
| `computed_negative_zero_albedos` | albdif, albdir -0 | |
| `computed_without_ifrad` | fractions without `ifrad` | the computed branch never looks the radiative fractions up |
| `abort_albdif_negative`, `abort_albdir_negative` | albdif -1e-300; albdir -0.07 and no `So_anidr` | "namelist not initialized", ahead of MCT's lookups |
| `abort_xao_without_anidr`, `abort_xao_without_swup`, `abort_a2x_without_swvdf`, `abort_albav_without_ofrad` | | MCT stopping on a missing field |

`aborts.json` keeps each stop's line, the stand-in's `shr_sys_abort: `
prefix left out. Every orbital case also records xao and the fractions after
each call; `ifrad`/`ofrad` are copied from `ifrac`/`ofrac` on the orbital
branch.

## Grading

`tests/test_e3sm_ocnalb_parity.py` runs `woof.hex.coupled.ocnalb_e3sm`:
with `WOOF_GLIBC239_LIBM64=1` in exact mode (the opt-in transcription of
glibc 2.39's sin, cos and asin, LGPL, never shipped) every word of xao and
the fractions after every call must be bit-identical, old cases and
orbital; each E3SM stop the same line and each MCT stop the same missing
attribute. Without the opt-in, `physics_mode='correct'` (correctly rounded
sin, cos and asin, `cr_trig64_g239.cuh`) is within 1 ulp per word: the
test pins the measured (xao words that differ, max ulp) per case
(`orbital_present` (2, 1), `orbital_cday_edges` (4, 1), every other 0).
`physics_mode='exact'` without the opt-in is refused by name, and the
non-orbital cases run in either mode without any trig text compiled.
