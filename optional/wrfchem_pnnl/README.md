# WRF-Chem PNNL files (opt-in)

These are Battelle/PNNL-terms code. Read `NOTICE.md` and `LICENSE` before
using or redistributing anything here.

```
WOOF_ENABLE_WRFCHEM_PNNL=1 WOOF_WRF_SOURCE=/path/to/WRF-4.7.1 \
    pixi run -e default python -m pytest tests/test_wrfchem_pnnl_activate_parity.py
```

```python
from woof import optin
pnnl = optin.load("wrfchem_pnnl")   # refuses by name unless enabled
```

Plan (roadmap P7): `phys/module_mixactivate.F` (`activate`, then the column
driver `mixactivate` with `explmix` and `loadaer`, and the SORGAM wrapper
`module_mixactivate_wrappers.F`), then the modal optics (`optical_driver.F`,
`module_optical_averaging.F`, `module_fastj_mie.F`). Each is ported exactly
and graded bitwise against a gfortran -O0 oracle of the pinned file. The
clean-room defaults (P8 activation, P9 optics) are graded against these
ports within a stated tolerance.

Done so far: the opt-in door; `activate` (with `maxsat`), bitwise against its oracle on 112 cases; and the
column driver `mixactivate` (with `explmix`, `loadaer`, `cal_cldfra2`), one thread per column, bitwise on a
modal and a sectional tile over two calls
(`oracle/activate`, `woof_wrfchem_pnnl/activate.py`). MOSAIC's wrapper `mosaic_mixactivate` (`woof_wrfchem_pnnl/mosaic_mixactivate.py`): what it hands
`mixactivate` for chem_opt 9 (MOSAIC's description, the sections' bulk hygroscopicity) is bitwise against
`oracle/mosaic_mixactivate` on 14 columns. MOSAIC's cloud chemistry (`mosaic_cloudchem_driver` with the CMU bulk aqueous chemistry and
its DVODE integrator, `mosaic_cloudchem.cu`, `Setup(runtime, kernel=CLOUDCHEM_KERNEL).cloudchem`) is bitwise against
`oracle/mosaic_cloudchem` on 28 columns, and so is its wet scavenging (`wetscav_cbmz_mosaic`, `Setup.wetscav`).  The sectional
aerosol optics of aer_op_opt 3-5 (`optical_averaging` with `optical_prep_sectional` and the core/shell Mie of
`mieaer_sc`, `DMIESS` and `PFCNPARTICLE`; `mosaic_optics.cu`, `Setup(runtime, kernel=OPTICS_KERNEL).optics`) is
bitwise against `oracle/mosaic_optics` on 20 columns for each option (kernel only: no forecast process binds it yet).

MOSAIC (roadmap P11, WRF v4.8.1): MOSAIC v1's box `mosaic` (`chem/module_mosaic_therm.F`, the whole call tree:
MESA phase state, ASTEM gas-particle transfer, SOA partitioning, n2o5_hetchem's uptake) runs one thread per
grid box, bitwise against its oracle on 168 boxes of the 4-bin CBM-Z/MOSAIC packages (`oracle/mosaic`,
`woof_wrfchem_pnnl/mosaic.py`, `tests/test_wrfchem_pnnl_mosaic_parity.py`). It needs no file of your own:

```
WOOF_ENABLE_WRFCHEM_PNNL=1 pixi run -e default python -m pytest tests/test_wrfchem_pnnl_mosaic_parity.py
```

The column step (`woof_wrfchem_pnnl.mosaic.launch_column`): what `mosaic_aerchem_driver` runs for one (i, j)
between its two `mapaer_tofrom_host` calls -- `aerchemistry` (`mosaic`, then the section regridding
`move_sections`, on every level), new-particle formation (`mosaic_newnuc_1clm`) and coagulation
(`mosaic_coag_1clm`) -- one thread per column, bitwise against its oracle on 42 columns of 20 levels set up by
WRF's own `init_data_mosaic_asect` for chem_opt 7 (`oracle/mosaic_column`,
`tests/test_wrfchem_pnnl_mosaic_column_parity.py`).

The driver layer (`woof_wrfchem_pnnl.mosaic.Setup`): WRF's own `init_data_mosaic_asect` on device from the
Registry's species indices and the namelist, then, one thread per column on the chem array, `mosaic_aerchem_driver`
(chem and moist into rsub, the aerosol step, back), `mosaic_drydep_driver` (aerosol dry deposition velocities) and
`mosaic_addemiss` (anthropogenic aerosol emissions and sea salt), bitwise against `oracle/mosaic_driver` on 28
columns each (`tests/test_wrfchem_pnnl_mosaic_driver_parity.py`).  MOSAIC's dust schemes (dust_opt 2 and 13) record a
fatal if reached.

CBM-Z's gas phase (`woof_wrfchem_pnnl.cbmz.Cbmz`): `cbmz_driver` (the mechanism, integrated box by box by
RODAS3), `cbmz_addemiss_anthro` and `cbmz_init_wrf_mixrats`, one thread per column, bitwise against `oracle/cbmz`
on 28 columns each (`tests/test_wrfchem_pnnl_cbmz_parity.py`).  A box whose RODAS integration fails records a fatal
where WRF falls back to LSODES.

Bound to a forecast through the `chem_opt = 7` door: the main tree's `cbmz_mosaic_4bin` set and its processes `chem.cbmz` and `aerosol.mosaic` (`woof/core/chem_cbmz.py`, `woof/core/chem_mosaic.py`) load this package with `woof.optin.load`, so without `WOOF_ENABLE_WRFCHEM_PNNL=1` the door refuses chem_opt 7 by name.  `drydep.mosaic` (aer_drydep_opt 1) and `emission.cbmz` (emiss_opt 4) run this package's `mosaic_drydep_driver`, `cbmz_addemiss_anthro` and `mosaic_addemiss` the same way; Wesely gas deposition is the main tree's.  `chem_opt = 9` adds `activation.mosaic` (`mosaic_mixactivate`; its erfc is built from your WRF tree, `WOOF_WRF_SOURCE`), `cloudchem.mosaic` and `wetdep.mosaic` (`Setup(runtime, kernel=CLOUDCHEM_KERNEL)`), the last for Lin or Morrison-aerosol microphysics only.

BEIS 3.1.4 (`bio_emiss_opt = 2`, WRF v4.8.1): `chem/module_bioemi_beis314.F`'s `bio_emissions_beis314` and
`add_biogenics`' BEIS314 case run one thread per column (`woof_wrfchem_pnnl/beis.py`, `beis.cu`), bitwise against
its oracle on 8 cases x 240 columns (`oracle/beis`, built on glibc 2.43; `tests/test_wrfchem_pnnl_beis_parity.py`).
It is here, not in the default build, because that file's `getpar` is SMOKE code under MCNC's 2001 copyright
("see file COPYRIGHT for conditions of use", a file WRF does not carry; SMOKE's current repository is MIT). It is
bound to the WRF route's chem driver (process `emission.beis`, woof/core/chem_beis.py) and reads the user's
`wrfbiochemi_d<nn>` reference emissions (`bio_emiss_input`).
