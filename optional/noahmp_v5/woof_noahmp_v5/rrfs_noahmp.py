# WOOF-OPTIN: noahmp-v5
"""Noah-MP v5.0 on the hex RRFS-MPAS fork route's resident GPU path: ``config_lsm_scheme='sf_noahmp'``.

UCAR's Noah-MP terms govern this module (../LICENSE), not the Apache License 2.0.  The licence gate
(woof.hex.licence_gate.install_optional_port) registers it as ``woof.hex.mpasphys.rrfs.noahmp``, the module the
RRFS suite rows' land_surface sf_noahmp entry names, for a run that names ``--licence-opt-in ucar-noahmp``.  Nothing
registers without the opt-in, and sf_noahmp then stays refused by name, as in every distribution.

The fork (RRFSx/MPAS-Model) carries MPAS v8.4.2's physics_noahmp and glue with its own changes; each fork commit runs
the translation of its own tree (tools/translate.py --tree), through noahmp_v842's binding:

* 1d6e370e (row mpasphys_rrfs): kernels/noahmp_v5_rrfs_1d6e370e.cuh.  Its words differ from v8.4.2's in two places:
  EnergyVarOutTransfer's Q2MXY is the 2 m mixing ratio of the 2 m specific humidity, q2/(1-q2), where v8.4.2
  blends Q2MBXY and Q2MVXY by FVEGXY (EnergyVarOutTransferMod.F90:139); and lsm_noahmp_toMPAS copies zsnsoxy's soil
  levels with ``n = ns - nsoil + 1`` (mpas_atmphys_driver_lsm_noahmp.F:857-863; the same words as v8.4.2's
  ``n = ns - nsnow`` when nSoilLevels = nSnowLevels + 1, as MPAS's 4 and 3).  Its other changes are array syntax and
  declarations with no word of difference (noahmp_init's ``n`` is implicitly integer, as gfortran types it).
* 44c0849 (row mpasphys_rrfs_44c0849): the v8.4.2 translation, kernels/noahmp_v5.cuh.  The fork's tree translates to
  the same routines word for word (``translate.py RRFS_44c0849 kernels/noahmp_v5.cuh --tree rrfs-44c0849
  --check-code``: its fromMPAS binds output_noahmp's t2m/q2m fields and never reads them, which numbers the pool enum
  differently and changes no routine).  That row's resident glue declares only RUC selections (hrrrv5 and its
  named variants); this package adds each of them with sf_noahmp in sf_ruc's place.  The fork's driver_seaice and
  atmphys_sfc_diagnostics are byte for byte 1d6e370e's, so its sf_noahmp sea ice is the same rrfs.noah_seaice, and
  sf_mynnsfclay takes the land-surface flag as the fork passes it (flagc_lsm, mpas_atmphys_driver_sfclayer.F:1419).

What runs, as the fork runs it: init_lsm_noahmp at physics_init (mpas_atmphys_init.F:409-414, after the surface
layer's init) and driver_lsm_noahmp each land-surface step (mpas_atmphys_driver.F:315-320), then the fork's
driver_seaice sf_noahmp case (seaice_noah, rrfs.noah_seaice, as sf_noah's without noahres/potevp/snopcx) and
atmphys_sfc_diagnostics' sf_noahmp case (t2mxy, q2mxy; v8.4.2's, sfclay_mm5_v842.run_native_diagnostics).  The
fork's noahmp_init stores the clock's time step as dtbl (noahmpinit.F:282), on every mode: the fork rows declare no
correction for Noah-MP.  The resident targets this adds are the fork row's Noah targets with sf_noahmp in their
place on 1d6e370e, and the 44c0849 row's RUC targets with sf_noahmp in theirs (the rest of each selection
unchanged; its sea ice and surface diagnostics are the sf_noahmp cases of the fork's drivers).
"""
from __future__ import annotations

import numpy as np

from . import noahmp_v842 as binding

SCHEME = "sf_noahmp"
#: suite row -> the translation it runs (column.HEADERS)
TREES = {"mpasphys_rrfs": "rrfs-1d6e370e", "mpasphys_rrfs_44c0849": "mpas-v842"}
#: rows whose resident glue gains sf_noahmp -> the land surface of the row's targets it takes the place of
ADMITTED_ROWS = {"mpasphys_rrfs": "sf_noah", "mpasphys_rrfs_44c0849": "sf_ruc"}

#: the land-surface slot's post-LSM transaction (the table row's post_lsm_diagnostics)
from woof.hex.mpasphys.sfclay_mm5_v842 import run_native_diagnostics  # noqa: E402,F401


def tree_for(config) -> str:
    key = getattr(config, "table_key", None)
    if key not in TREES:
        raise ValueError(f"rrfs.noahmp runs on the RRFS suite rows {sorted(TREES)}, not {key!r}")
    return TREES[key]


def initialize(framework) -> None:
    """init_lsm_noahmp on the ported RRFS framework (FrameworkInitializationRRFS.physics_init)."""
    tree = tree_for(framework.session.config)
    # the fork's noahmp_init (noahmpinit.F:282): dtbl = the clock's time step
    # and no v8.4.2 finding (OB6 included): the fork rows declare none, so its correct mode keeps the fork's words
    binding.initialize(framework, tree=tree, dt=np.float32(float(framework.native.clock_state.dt)), corrections=())


bind_forecast = binding.bind_forecast
forecast_callback = binding.forecast_callback


def _register():
    """Register sf_noahmp's init with the ported RRFS framework and its resident targets with the RRFS rows.

    Runs when the licence gate loads this module (the run named ucar-noahmp); a run without the opt-in never
    imports it, so neither registration exists there."""
    from woof.hex.physics_suites import load_table
    from woof.hex.mpasphys import route_table
    from woof.hex.mpasphys.rrfs import framework_init_rrfs
    framework_init_rrfs.register_land_surface_init(SCHEME, initialize)
    table = load_table()
    for key, replaced in ADMITTED_ROWS.items():
        for target in table[key].get("resident", {}).get("targets", ()):
            named = target.get("land_surface")  # one scheme, or a list of alternatives
            if replaced in ((named,) if isinstance(named, str) else named or ()):
                route_table.register_resident_target(key, dict(target, land_surface=SCHEME))


_register()
