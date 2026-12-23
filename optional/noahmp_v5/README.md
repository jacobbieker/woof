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
pixi run -e default python -m pytest optional/noahmp_v5/tests
```
