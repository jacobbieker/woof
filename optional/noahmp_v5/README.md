# Noah-MP v5.0 (opt-in, UCAR's Noah-MP terms: no sale)

Read `NOTICE.md` and `LICENSE` first. A build or product that contains this directory may not be sold.

In a source checkout, run an MPAS suite with `config_lsm_scheme='sf_noahmp'` and name the terms:

```
woof hex forecast ... --licence-opt-in ucar-noahmp
```

(`WOOF_HEX_LICENCE_OPT_IN=ucar-noahmp` does the same). That alone enables this package; without it the run is
refused by name, as in every distribution. The wheels, the sdist, the container image and the release snapshot do
not carry this directory, so an installed woof never has it.

```
pixi run -e default python -m pytest optional/noahmp_v5/tests     # host build; WOOF_BACKEND=cuda or mlx adds the device
```

The column is graded word for word against MPAS v8.4.2's own Fortran.  To rebuild the oracle and grade the whole
option matrix on a mesh's land columns (gfortran from the `mpas-oracle` environment; MPAS a pinned MPAS-Model tree):

```
pixi run -e mpas-oracle python optional/noahmp_v5/oracle/build.py MPAS BUILD
python optional/noahmp_v5/oracle/gen_harness.py optional/noahmp_v5/woof_noahmp_v5/kernels/noahmp_v5.cuh h.cpp
g++ -std=c++17 -O2 -ffp-contract=off -I optional/noahmp_v5/woof_noahmp_v5/kernels h.cpp -o h
python optional/noahmp_v5/oracle/matrix.py BUILD ./h x1.2562.init.nc OUT --steps 12
python optional/noahmp_v5/tools/translate.py MPAS optional/noahmp_v5/woof_noahmp_v5/kernels/noahmp_v5.cuh --check
```

Two gfortran -O3 behaviours the translation follows, because the words depend on them (tools/translate.py):
GCC folds cos(atan(x)) into 1/sqrt(x*x+1) (CanopyRadiationTwoStream, iopt_rad = 1), and MAX/MIN return their
constant operand on a tie or a NaN (Transpiration's MAX(x, 0.) of -0. is +0.; the pedotransfer's MIN(NaN, 12.)
is 12. for very sandy soils, iopt_soil = 3).  MAX/MIN of two variables on a tie or a NaN are left to gfortran's
register allocation; no case has met one.
