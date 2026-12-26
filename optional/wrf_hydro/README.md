# WRF-Hydro routing (opt-in)

UCAR-licensed; read `NOTICE.md` and `LICENSE` before using or redistributing.

```
WOOF_ENABLE_WRF_HYDRO=1 pixi run -e default python -m pytest tests/test_wrf_hydro_subsurface_parity.py
```

```python
from woof import optin
hydro = optin.load("wrf_hydro")          # refuses by name unless enabled
routing = hydro.SubsurfaceRouting(...)
```

Numerics: the opt-in units follow the rest of WOOF (`woof/numerics.py`).
In the default `fast` mode the compile boundary drops their `--fmad=false`, so
NVRTC fuses multiply-adds and results can sit a few ULP from WRF-Hydro (the
diffusive channel's DIFFUSION does).  `strict` (`GPUWM_NUMERICS=strict` or
`GPUWM_WRF_EXACT=1`, which the test battery's conftest sets) keeps the
no-contraction request, and every WRF-Hydro and NEMO parity test's bitwise
claim holds there.

Ported: subsurface and overland routing (`rt_option = 1`); the LSM <-> routing
grid disaggregation and aggregation; reach channel routing (Muskingum and
Muskingum-Cunge, channel_option 1 and 2); the diffusive wave on nodes
(channel_option 3) with level-pool lakes; the groundwater bucket
(GWBASESWCRT 1 and 2).  The coupled driver (`woof_wrf_hydro.coupled`:
HYDRO_ini from the domain files and wrf_cpl_HYDRO/HYDRO_exe, reached from a
forecast with `--wrf-hydro HYDRO.NAMELIST`, see `woof/wrf_hydro_route.py`).
lake_option 3's persistence/level-pool hybrid and RFC-forecast reservoirs
(`woof_wrf_hydro.reservoir_da`).  Restarts: WRF-Hydro's HYDRO_RST files,
written every rst_dt minutes and read from RESTART_FILE with rst_typ,
GW_RESTART and RSTRT_SWC (`woof_wrf_hydro.restart_file`; oracle
`oracle/build_restart.sh`, `fixtures/restart`), and woof checkpoints of the
whole routing state (`WrfHydroCoupled.checkpoint_arrays`).
`woof_wrf_hydro.namelist.read("hydro.namelist")` maps
WRF-Hydro's namelist to these pieces and refuses unported options by name
(docs/coupling/WRF-HYDRO-NEMO.md).

`UDMP_OPT = 1` (the NWM user-defined mapping on Route_Link reaches) is
`woof_wrf_hydro.udmp`: udmap_file's weights, RunOffDisag,
drive_CHANNEL_RSL's lateral inflow and reach loop, and the NHDPlus bucket;
the coupled oracle's udmp variants grade it.  Streamflow nudging
(`&NUDGING_nlist`, `woof_wrf_hydro.nudging`) runs on that path, as WRF-Hydro's
nudging build does, with temporal and bias persistence and the
nudgingLastObs files; `build_coupled.sh` builds with `WRF_HYDRO_NUDGING`
when the case's hydro.namelist has the group.  WRF 4.8.1's
`diversions_file` is `woof_wrf_hydro.diversions`.

Two WRF-Hydro trees: WRF 4.8.1's `hydro/` (`version = "wrf_481"`, the
default) and WRF 4.7.1's (`version = "wrf_471"`; `--wrf-hydro-version
wrf_471` on the forecast route), the tree the port was transcribed from.
Their routing differs in one place: 4.8.1's reach commit keeps a reservoir
reach's outflow (module_channel_routing.F90 :879), which 4.7.1 overwrites
with zero.  The build scripts' default stays `wrf_471`.  `oracle/build_channel.sh` and
`oracle/build_coupled.sh` take `wrf_481` as a third argument to build the
4.8.1 oracle (`fixtures/channel481`, `fixtures/coupled/coupled-*481-*`).
