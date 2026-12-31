# WOOF-OPTIN: noahmp-v5
"""MPAS's Noah-MP glue on the device against MPAS v8.4.2's own (and the RRFSx fork's), word for word (UCAR's terms).

THE BREAKAGES THESE PREVENT
---------------------------
1. init_lsm_noahmp or driver_lsm_noahmp on the device (woof_noahmp_v5.noahmp_v842: the host's NoahmpIO from
   NoahmpIOVarInitDefault and NoahmpReadTable, then the translated noahmp_init / NoahmpInitMain /
   NoahmpSnowInitMain, lsm_noahmp_fromMPAS, NoahmpDriverMain and lsm_noahmp_toMPAS) leaves a NoahmpIO word or a
   pool word that MPAS's own code, compiled by gfortran at the native flags, would not.
2. The pool arenas (gather before a call, scatter of the fields the glue writes after) lose or move a word.

The fixtures (glue_fixtures/<case>) are calls of oracle/glue_case.py on 64 x1.2562 cells (glacier, snow, sea ice,
land and open water, by a fixed rule) under MPAS's defaults and three option rows, with the oracle's words from
oracle/replay.py (nmp_glue_oracle, oracle/build_glue.py).  The rrfs-1d6e370e-* fixtures are the same calls of the
RRFSx fork's translation (glue_case.py --tree rrfs-1d6e370e), graded by the glue oracle built from the fork's tree
(RRFSx/MPAS-Model 1d6e370e: its EnergyVarOutTransfer Q2MXY and toMPAS zsnsoxy copy, rrfs_noahmp.py).  The
wrf-hydro-* fixtures are MPAS v8.4.2's physics_noahmp built with -DWRF_HYDRO (glue_case.py --wrf-hydro: a drawn
ponded head each step), graded by the glue oracle built the same way (build_glue.py --wrf-hydro); the test hands the
port the head the oracle read and grades the infiltration excess, drainage and tile drainage planes it hands back.
runsrf-8-rain-10 (glue_case.py --option iopt_runsrf=8 --option iopt_runsub=8 --rain-scale 10) and wrf-hydro-runsrf-8
(--wrf-hydro --option iopt_runsrf=8) run dynamic VIC under heavy inflow, where RunoffSurfaceDynamicVic reads DepthYTmp
before setting it and gfortran's frame decides the branch (tools/translate.py DYNAMIC_VIC_WORD).  Device only (CUDA, or Metal through woof's translator):
the host build is graded the same way by running glue_case.py with WOOF_BACKEND=host and replay.py.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parent
sys.path.insert(0, str(PACKAGE / "oracle"))
sys.path.insert(0, str(PACKAGE))
import dump  # noqa: E402

FIXTURES = HERE / "glue_fixtures"
CASES = sorted(p.name for p in FIXTURES.iterdir() if p.is_dir())
SCRATCH = ("i", "j", "ice")


@pytest.fixture(autouse=True)
def _registries(monkeypatch):
    """Importing noahmp_v842 registers sf_noahmp with the resident slot and the framework's init (as the licence
    gate's load does): keep that inside each test, so the rest of the session sees woof's own tables."""
    from woof.hex.mpasphys import framework_init_v842, resident_v842
    monkeypatch.setattr(resident_v842, "RESIDENT_SCHEMES", dict(resident_v842.RESIDENT_SCHEMES))
    monkeypatch.setattr(framework_init_v842, "LAND_SURFACE_INITIALIZERS",
                        dict(framework_init_v842.LAND_SURFACE_INITIALIZERS))
    from woof.hex.mpasphys import wrf_hydro_v842
    monkeypatch.setattr(wrf_hydro_v842, "SCHEMES", dict(wrf_hydro_v842.SCHEMES))
    monkeypatch.setattr(wrf_hydro_v842, "BUILDS", dict(wrf_hydro_v842.BUILDS))
    yield
    for name in ("woof_noahmp_v5.noahmp_v842",):
        sys.modules.pop(name, None)


def _device():
    from woof import backend
    if backend.active() not in ("cuda", "mlx"):
        pytest.skip("the glue runs on the device (WOOF_BACKEND=cuda or mlx)")
    import cupy as cp
    return cp


def _pools(path, values, tree="mpas-v842"):
    """A fixture's pools as the port binds them: NMPPOOL_ id -> array (qv's plane of state/scalars)."""
    from woof_noahmp_v5 import noahmp_v842 as port
    members = dump.read(path)
    table = port.glue_table(tree)
    out = {}
    for ident, row in table["pools"].items():
        name = f"{row['pool']}/{row['field']}" + (f"/{row['component']}" if row["component"] else "")
        if name in members:
            out[ident] = np.asfortranarray(np.asarray(members[name].value))
    return out


def _fortran_pools(path, values):
    from replay import ported_pools
    return ported_pools(dump.read(path), values)


def _ours(fields, tree="mpas-v842"):
    from woof_noahmp_v5 import noahmp_v842 as port
    table = port.glue_table(tree)
    out = {}
    for ident, a in fields.items():
        row = table["pools"][ident]
        name = f"{row['pool']}/{row['field']}" + (f"/{row['component']}" if row["component"] else "")
        host = np.asarray(a) if isinstance(a, np.ndarray) else __import__("cupy").asnumpy(a)
        out[name] = dump.Member(name, 1 if row["kind"] == "f" else 0, [1] * host.ndim, host)
    return out


@pytest.mark.parametrize("case", CASES)
def test_the_glue_gives_mpas_words_on_the_device(case):
    cp = _device()
    from woof_noahmp_v5 import noahmp_v842 as port
    directory = FIXTURES / case
    init = json.loads((directory / "init000000-before.settings.json").read_text())
    # the translation the fixture's calls ran (glue_case.py --tree; the RRFSx fork's for rrfs-* fixtures)
    tree = init.get("tree", "mpas-v842")
    configs = {f"config_noahmp_{k}": v for k, v in init["options"].items()}
    configs.update(config_do_restart=bool(init["config_do_restart"]),
                   config_urban_physics=bool(init["config_urban_physics"]),
                   config_microp_scheme=init["config_microp_scheme"],
                   config_convection_scheme=init["config_convection_scheme"], __index_qv=int(init["index_qv"]))
    host = _pools(directory / "init000000-before.pools.dump.gz", init, tree)
    table = port.glue_table(tree)

    def get(pool, field):
        for ident, row in table["pools"].items():
            if row["pool"] == pool and row["field"] == field and ident in host:
                return host[ident]
        return None

    calendar = {k: init[k] for k in ("year", "month", "day", "curr_julday")}
    state = port.init_lsm_noahmp(get, configs, dims=init["dims"], llanduse=init["llanduse"],
                                 dt=np.float32(init["dt"]), calendar=calendar,
                                 xice_threshold=np.float32(init["xice_threshold"]), cp=cp, tree=tree)
    differ = dump.compare(dump.read(directory / "init000000-fortran.noahmpio.dump.gz"), state.members(),
                          skip=SCRATCH, zero_sign=False)
    assert not differ, f"init NoahmpIO: {differ}"
    differ = dump.compare(_fortran_pools(directory / "init000000-fortran.pools.dump.gz", init),
                          _ours({k: v for k, v in host.items() if k in table["reads"]["noahmp_init"]}, tree),
                          zero_sign=False)
    assert not differ, f"init pools: {differ}"
    steps = sorted(p.name.split("-")[0] for p in directory.glob("step*-before.settings.json"))
    assert steps, "a fixture has its land-surface steps"
    for tag in steps:
        values = json.loads((directory / f"{tag}-before.settings.json").read_text())
        fields = {k: cp.asarray(v)
                  for k, v in _pools(directory / f"{tag}-before.pools.dump.gz", values, tree).items()}
        fortran = dump.read(directory / f"{tag}-fortran.noahmpio.dump.gz")
        hydro = None
        if tree in port.HYDRO_TREES:
            # the routing's ponded head the call read (the column reads sfcheadrt and leaves it), fresh out planes
            hydro = {"sfcheadrt": cp.asarray(np.asarray(fortran["sfcheadrt"].value, np.float32))}
            hydro.update({name: cp.zeros(hydro["sfcheadrt"].size, cp.float32) for name in port.HYDRO_OUT})
        stops = port.driver_lsm_noahmp(state, fields, values, hydro=hydro)
        assert int(cp.asnumpy(stops).max()) == 0
        differ = dump.compare(fortran, state.members(), skip=SCRATCH, zero_sign=False)
        assert not differ, f"{tag} NoahmpIO: {differ}"
        if hydro is not None:
            for name in port.HYDRO_OUT:
                want = np.asarray(fortran[name].value, np.float32).view(np.uint32)
                assert np.array_equal(cp.asnumpy(hydro[name]).view(np.uint32), want), f"{tag} plane {name}"
            assert float(cp.asnumpy(hydro["infxsrt"]).max()) > 0, "a ponded head makes infiltration excess"
        differ = dump.compare(_fortran_pools(directory / f"{tag}-fortran.pools.dump.gz", values), _ours(fields, tree),
                              zero_sign=False)
        assert not differ, f"{tag} pools: {differ}"


def test_the_glue_table_names_what_mpas_binds():
    from woof_noahmp_v5 import noahmp_v842 as port
    table = port.glue_table()
    written = set(table["written"]["lsm_noahmp_tompas"])
    # toMPAS writes back every Noah-MP pool field and the surface fields MPAS's later schemes read
    for field in ("skintemp", "smois", "tslb", "sh2o", "snow", "snowh", "snowc"):
        assert f"NMPPOOL_sfc_input_{field}" in written
    for field in ("hfx", "qfx", "lh", "qsfc", "sfc_albedo", "sfc_emiss", "z0", "znt"):
        assert f"NMPPOOL_diag_physics_{field}" in written
    assert {"NMPPOOL_output_noahmp_t2mxy", "NMPPOOL_output_noahmp_q2mxy"} <= written
    assert not table["written"]["lsm_noahmp_frommpas"], "fromMPAS only reads the pools"
    assert "NMPPOOL_state_scalars_index_qv" in table["reads"]["lsm_noahmp_frommpas"]


def test_a_microphysics_without_snow_reads_zero_snow_and_graupel():
    """mp_kessler on the RRFS row: no package allocates diag_physics.snowncv or graupelncv, and fromMPAS reads
    them; the glue reads zero words there (the snow and graupel Kessler makes) rather than refusing the run.
    Any other absent field still refuses."""
    from woof_noahmp_v5 import noahmp_v842 as glue

    absent = set(glue.NO_FROZEN_FIELDS)

    def get(pool, field):
        return None if (pool, field) in absent else np.zeros(4, np.float32)

    configs = {"config_microp_scheme": "mp_kessler", "config_convection_scheme": "off",
               "config_noahmp_iopt_soil": 1, "__index_qv": 1}
    assert glue._pool_fields(get, configs, entries=("lsm_noahmp_frommpas",))
    absent.add(("diag_physics", "rainncv"))
    with pytest.raises(ValueError, match="rainncv"):
        glue._pool_fields(get, configs, entries=("lsm_noahmp_frommpas",))
