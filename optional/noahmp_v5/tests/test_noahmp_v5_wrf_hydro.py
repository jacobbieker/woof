# WOOF-OPTIN: noahmp-v5
"""Noah-MP v5.0's side of the WRF-Hydro exchange on the resident path (UCAR's Noah-MP terms, ../LICENSE).

THE BREAKAGES THESE PREVENT
---------------------------
1. A run with --wrf-hydro binds sf_noahmp's land-surface slot without the coupling's planes, or with the planes
   but the translation that has no WRF_HYDRO side (the ponded head would never reach the soil, and the routing
   would read zero infiltration excess and drainage).
2. The planes reach the column but the words differ from MPAS v8.4.2's physics_noahmp built with -DWRF_HYDRO
   (the glue oracle built with build_glue.py --wrf-hydro): NoahmpIO, the pools, and the infiltration excess,
   soil drainage and tile drainage planes handed back.

The slot's binding (noahmp_v842.bind_forecast) runs on a stand-in for the resident pool provider whose session
carries a stand-in coupling (the routing itself is woof.hex.mpasphys.wrf_hydro_v842's, graded with Noah).  Device
only (CUDA, or Metal through woof's translator).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parent
sys.path.insert(0, str(PACKAGE / "oracle"))
sys.path.insert(0, str(PACKAGE))
import dump  # noqa: E402

FIXTURE = HERE / "glue_fixtures" / "wrf-hydro-default"
SCRATCH = ("i", "j", "ice")


@pytest.fixture(autouse=True)
def _registries(monkeypatch):
    from woof.hex.mpasphys import framework_init_v842, resident_v842, wrf_hydro_v842
    monkeypatch.setattr(resident_v842, "RESIDENT_SCHEMES", dict(resident_v842.RESIDENT_SCHEMES))
    monkeypatch.setattr(framework_init_v842, "LAND_SURFACE_INITIALIZERS",
                        dict(framework_init_v842.LAND_SURFACE_INITIALIZERS))
    monkeypatch.setattr(wrf_hydro_v842, "SCHEMES", dict(wrf_hydro_v842.SCHEMES))
    monkeypatch.setattr(wrf_hydro_v842, "BUILDS", dict(wrf_hydro_v842.BUILDS))
    yield
    sys.modules.pop("woof_noahmp_v5.noahmp_v842", None)


def _device():
    from woof import backend
    if backend.active() not in ("cuda", "mlx"):
        pytest.skip("the glue runs on the device (WOOF_BACKEND=cuda or mlx)")
    import cupy as cp
    return cp


class _Coupling:
    """wrf_hydro_v842.WrfHydroService's slot side: the planes, attached at the first call on the pools."""

    def __init__(self, cp, ncells):
        self.cp, self.ncells, self.attached = cp, ncells, None
        self.planes_ = {name: cp.zeros((1, ncells), cp.float32)
                        for name in ("sfcheadrt", "infxsrt", "soldrain", "qtiledrain")}

    def planes(self, provider, fields):
        if self.attached is None:
            self.attached = sorted(fields)
        return self.planes_


class _Provider:
    def __init__(self, cp, state, pools, configs, init, coupling):
        self.cp, self.noahmp_v842_state, self._pools = cp, state, pools
        self._items = {"configs": configs, "scalar_state": {"xice_threshold": np.float32(init["xice_threshold"])}}
        self.session = SimpleNamespace(layout=SimpleNamespace(indices={("state", "index_qv"): int(init["index_qv"])},
                                                              dimensions={"nSoilComps": init["dims"]["nSoilComps"]}),
                                       wrf_hydro_service=coupling)
        self.calendar = {}
        self.native = SimpleNamespace(get_table=lambda name: (np.array(self.calendar[name.split(".")[-1]]),))

    def __getitem__(self, key):
        return self._items[key]

    def field(self, pool, field):
        return self._pools[pool, field]


def test_the_slot_carries_the_routing_planes_with_mpas_words():
    cp = _device()
    from woof_noahmp_v5 import noahmp_v842 as port
    tree = port.HYDRO_TREES[0]
    init = json.loads((FIXTURE / "init000000-before.settings.json").read_text())
    assert init["tree"] == tree
    configs = {f"config_noahmp_{k}": v for k, v in init["options"].items()}
    configs.update(config_do_restart=bool(init["config_do_restart"]),
                   config_urban_physics=bool(init["config_urban_physics"]),
                   config_microp_scheme=init["config_microp_scheme"],
                   config_convection_scheme=init["config_convection_scheme"])
    table = port.glue_table(tree)

    def pools(path):
        members = dump.read(path)
        out = {}
        for ident, row in table["pools"].items():
            name = f"{row['pool']}/{row['field']}" + (f"/{row['component']}" if row["component"] else "")
            if name in members:
                out[ident] = np.asfortranarray(np.asarray(members[name].value))
        return out

    host = pools(FIXTURE / "init000000-before.pools.dump.gz")
    by_name = {(row["pool"], row["field"]): ident for ident, row in table["pools"].items()}

    def get(pool, field):
        ident = by_name.get((pool, field))
        return host.get(ident) if ident else None

    state = port.init_lsm_noahmp(get, dict(configs, __index_qv=int(init["index_qv"])), dims=init["dims"],
                                 llanduse=init["llanduse"], dt=np.float32(init["dt"]),
                                 calendar={k: init[k] for k in ("year", "month", "day", "curr_julday")},
                                 xice_threshold=np.float32(init["xice_threshold"]), cp=cp, tree=tree)
    ncells = int(init["dims"]["nCellsSolve"])
    coupling = _Coupling(cp, ncells)
    for tag in sorted(p.name.split("-")[0] for p in FIXTURE.glob("step*-before.settings.json")):
        values = json.loads((FIXTURE / f"{tag}-before.settings.json").read_text())
        fortran = dump.read(FIXTURE / f"{tag}-fortran.noahmpio.dump.gz")
        device = {}
        for ident, a in pools(FIXTURE / f"{tag}-before.pools.dump.gz").items():
            row = table["pools"][ident]
            device[(row["pool"], row["field"])] = cp.asarray(a)
        # the component plane the glue binds (state/scalars/index_qv) is the provider's whole scalars field
        provider = _Provider(cp, state, device, configs, init, coupling)
        provider.calendar = {k: values[k] for k in ("year", "month", "day", "curr_julday")}
        for ident, row in table["pools"].items():
            if row["component"]:
                plane = device.pop((row["pool"], row["field"]))
                whole = cp.zeros((int(init["index_qv"]),) + plane.shape, plane.dtype)
                whole[int(init["index_qv"]) - 1] = plane
                device[(row["pool"], row["field"])] = whole
        coupling.planes_["sfcheadrt"][0, :] = cp.asarray(np.asarray(fortran["sfcheadrt"].value, np.float32))
        bound = port.bind_forecast(provider, SimpleNamespace(options={}, itimestep=int(values["itimestep"])))
        assert bound["hydro"] is coupling.planes_
        stops = port.driver_lsm_noahmp(bound["state"], bound["fields"], bound["values"], hydro=bound["hydro"])
        assert int(cp.asnumpy(stops).max()) == 0
        differ = dump.compare(fortran, state.members(), skip=SCRATCH, zero_sign=False)
        assert not differ, f"{tag} NoahmpIO: {differ}"
        for name in port.HYDRO_OUT:
            want = np.asarray(fortran[name].value, np.float32).view(np.uint32)
            got = cp.asnumpy(coupling.planes_[name][0]).view(np.uint32)
            assert np.array_equal(got, want), f"{tag} plane {name}"
    # the attach reads the soil state and classes the pools carry (the stand-in carries the glue's own fields)
    assert {"sh2o", "smois"} <= set(coupling.attached) <= {"dzs", "isltyp", "ivgtyp", "sh2o", "smois"}


def test_planes_and_translation_go_together():
    cp = _device()
    from woof_noahmp_v5 import noahmp_v842 as port
    state = SimpleNamespace(cp=cp, tree="mpas-v842")
    with pytest.raises(ValueError, match="-DWRF_HYDRO translation"):
        port.driver_lsm_noahmp(state, {}, {}, hydro={"sfcheadrt": cp.zeros(4, cp.float32)})
    state = SimpleNamespace(cp=cp, tree=port.HYDRO_TREES[0])
    with pytest.raises(ValueError, match="-DWRF_HYDRO translation"):
        port.driver_lsm_noahmp(state, {}, {})
