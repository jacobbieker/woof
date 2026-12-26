"""WRF-Hydro on the MPAS v8.4.2 suite route (woof.hex.mpasphys.wrf_hydro_v842), Noah first.

Host: the refusals by name, the WRF_HYDRO Noah source edits (each anchor found exactly once, the default
source untouched), and nothing attached without a hydro namelist.

On the device (CUDA or Metal, with the opt-in): the closed loop on the same hex cells, run twice, on the two routes, through the same
conservative cell <-> grid exchange and routing domain (tests/test_hex_wrf_hydro_gpu.py's synthetic domain and
Voronoi cells):

* R1, the hex WOOF route: WRF's Noah (``launch_noah(wrf_hydro=...)``, WRF 4.7.1 -DWRF_HYDRO) and
  :func:`woof.hex.wrf_hydro_hex.attach`'s seam;
* R2, this route: the MPAS Noah driver's WRF_HYDRO build (``noah_v842.replay_columns(hydro=...)``) and
  :class:`woof.hex.mpasphys.wrf_hydro_v842.WrfHydroService` on device pool views laid out as MPAS's
  (soil ``(nSoilLevels, nCells)``).

Each cell carries one of the WRF Noah oracle's columns (woof/data/noah/oracle/noah-lsm-wrf-hydro.csv, case 25
held out).  The two routes must agree word for word over the first cycle (soil, the three planes, the skin,
the routing state) and within ROUTE_ULP after it, and the exchange must conserve water as R1's test requires.
"""
from __future__ import annotations

import datetime
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu
from woof import optin

REASON = optin.unavailable_reason("wrf_hydro")
F32 = np.float32
#: the bound on the two routes' difference after the first cycle (see the closed-loop test)
ROUTE_ULP = 4


#: The backends the route's Noah slot (its hex-cuda port) runs on: CUDA, and Metal through woof's CuPy facade,
#: which translates the same unit (default and WRF_HYDRO builds) to Metal Shading Language.
DEVICE_BACKENDS = ("cuda", "mlx")


def _on_device() -> bool:
    try:
        from woof import backend
        return backend.active() in DEVICE_BACKENDS
    except Exception:  # noqa: BLE001
        return False


#: The words are graded on CUDA and on Metal, against the same references (WRF's Noah oracle, R1's words; WRF's
#: own Noah on R1 is 0 ulp to that oracle on Metal, docs/coupling/WRF-HYDRO-NEMO.md's table).  The host facade
#: (WOOF_BACKEND=host) runs the device kernels as host C++, where the WRF oracle's words are not the reference
#: (the R1 parity test differs there too), so these tests skip there.
requires_device = pytest.mark.skipif(not _on_device(),
                                     reason="the MPAS route's Noah words are graded on CUDA and Metal")


# ------------------------------------------------------------------------------------------------- host

def _config(scheme="sf_noah", backend=None, pbl_interval="none", active=True):
    from woof.hex.mpasphys.driver_v842 import Backend
    return SimpleNamespace(selectors={"land_surface": scheme}, backends={"land_surface": backend or Backend.HEX_CUDA},
                           options={"config_pbl_interval": pbl_interval}, active=lambda slot: active)


def _layout(restart=False):
    return SimpleNamespace(configs={"config_do_restart": restart})


def _refusal(config=None, layout=None, *, moving=None, execution=None, arguments=None):
    from woof.hex.mpasphys.wrf_hydro_v842 import refusal
    return refusal(arguments or SimpleNamespace(), config or _config(), layout or _layout(),
                   moving=moving, execution=execution)


def test_noah_on_hex_cuda_is_admitted():
    assert _refusal() is None


@pytest.mark.parametrize("case, words", [
    (dict(config=_config(scheme="sf_noahmp")), "couples Noah"),
    (dict(config=_config(active=False)), "has none"),
    (dict(config=_config(pbl_interval="00:30:00")), "config_pbl_interval"),
    (dict(layout=_layout(restart=True)), "native-file restart"),
    (dict(execution=object()), "same-host ranks"),
    (dict(arguments=SimpleNamespace(samehost_devices="0,1")), "same-host ranks"),
    (dict(moving=SimpleNamespace(checkpoint_seconds=(3600.0,), fixed_mesh=True)), "--checkpoint-hours"),
])
def test_routes_that_cannot_carry_the_routing_are_refused_by_name(case, words):
    reason = _refusal(**case)
    assert reason is not None and words in reason, reason


def test_native_fortran_noah_is_refused():
    from woof.hex.mpasphys.driver_v842 import Backend
    reason = _refusal(config=_config(backend=Backend.NATIVE_CPU))
    assert reason is not None and "hex-cuda" in reason


def test_the_wrf_hydro_edits_apply_once_and_leave_the_default_source_alone():
    from woof.hex.mpasphys import noah_v842 as noah
    from woof.hex.mpasphys.noah_wrf_hydro_v842 import EDITS, hydro_source
    source = (noah._device_math_source() + noah._CORE_CUDA + noah._ENTRY_CUDA + noah._LANDUSE_CUDA
              + noah._MPAS_IO_CUDA + noah._STATE_CUDA)
    assert "HYDRO[" not in source and "SFCWATR = PCPDRP" not in source
    hydro = hydro_source(source)
    for _, replacement, _ in EDITS:
        assert replacement in hydro
    assert hydro.count("float* hydro") == 2
    noah._shared_tables_source(hydro)  # the shared-tables rewrite still finds its six entries
    with pytest.raises(ValueError, match="anchor found 0 times"):
        hydro_source(hydro)


@pytest.mark.parametrize("shared", [True, False])
def test_the_wrf_hydro_build_takes_the_default_builds_compile(monkeypatch, shared):
    """The WRF_HYDRO module is the default's composed source with the edits, handed to the same compile
    (``_compile_module``: NVRTC on CUDA, the facade's Metal translation on WOOF_BACKEND=mlx), with the same
    shared-tables rewrite; no backend-specific branch of its own."""
    import contextlib
    import sys
    from woof.hex.mpasphys import noah_v842 as noah
    from woof.hex.mpasphys.noah_wrf_hydro_v842 import hydro_source
    seen = []
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(
        cuda=SimpleNamespace(Device=lambda device: contextlib.nullcontext())))
    monkeypatch.setattr(noah, "_compile_module", lambda source, reserve_stack=True: seen.append(
        (source, reserve_stack)) or len(seen))
    noah._module_for.cache_clear()
    try:
        noah._module_for(0, shared, False)
        noah._module_for(0, shared, True)
    finally:
        noah._module_for.cache_clear()
    (default, stack_default), (hydro, stack_hydro) = seen
    base = noah._urban_thermal_source(noah._device_math_source() + noah._CORE_CUDA + noah._ENTRY_CUDA
                                      + noah._LANDUSE_CUDA + noah._MPAS_IO_CUDA + noah._STATE_CUDA)
    rewrite = noah._shared_tables_source if shared else (lambda source: source)
    assert default == rewrite(base) and hydro == rewrite(hydro_source(base))
    assert stack_default == stack_hydro == (not shared)


def test_without_a_namelist_nothing_is_attached(monkeypatch):
    from woof.hex.mpasphys.wrf_hydro_v842 import attach
    monkeypatch.delenv("WOOF_WRF_HYDRO_NAMELIST", raising=False)
    session = SimpleNamespace(hooks=SimpleNamespace(external={}))
    assert attach(session, None, start="2020-01-01_00:00:00", scheme="sf_noah") is None
    assert session.hooks.external == {} and not hasattr(session, "wrf_hydro_service")


# ------------------------------------------------------------------------------------------- CUDA, Metal

class _Pools:
    """Device pool views as NativeDevicePoolViews hands them to a glue: solve-cell arrays, begin/commit."""

    def __init__(self, cp, fields, dt):
        self.cp, self.fields, self.dt = cp, fields, dt
        self.transactions = 0

    def begin(self, call, descriptor):
        self.transactions += 1
        return self

    def commit(self):
        pass

    def field(self, pool, name):
        return self.fields[name]

    def __getitem__(self, name):
        assert name == "scalar_state"
        return {"dt_pbl": self.dt}


@requires_gpu
@requires_device
@pytest.mark.skipif(REASON is not None, reason=f"opt-in rule: {REASON}")
def test_the_closed_loop_agrees_with_the_hex_woof_route_and_conserves(tmp_path, monkeypatch):
    cp = pytest.importorskip("cupy")
    import test_hex_noah_wrf_hydro_v842_gpu as oracle
    import test_hex_wrf_hydro_gpu as r1
    from woof.core.noah import launch_noah, load_tables, pack_params
    from woof.hex.hydro_remap import mesh_cells
    from woof.hex.mpasphys.noah_v842 import replay_driver_planes
    from woof.hex.mpasphys.wrf_hydro_v842 import WrfHydroService
    from woof.core.fp32_ulp import fp32_ulp_distance
    from woof.hex.wrf_hydro_hex import attach
    from woof.verify.noah_oracle import (FIXTURE_DT, FIXTURE_DZS, FIXTURE_ISICE, FIXTURE_ISURBAN,
                                         FIXTURE_ITIMESTEP, FIXTURE_XICE_THRESHOLD, load_noah_oracle)

    namelist = r1._domain(tmp_path / "dom")
    monkeypatch.setenv("WOOF_WRF_HYDRO_OUTPUT", str(tmp_path / "out-r2"))
    mesh = r1._hex_mesh()
    cells = mesh_cells(mesh)
    nc = len(cells.area)
    rows = oracle._rows("noah-lsm-wrf-hydro.csv")
    fixture = load_noah_oracle("noah-lsm-wrf-hydro.csv")
    keep = [k for k, row in enumerate(rows) if int(row["case"]) not in oracle.HELD_OUT_CASES]
    pick = np.asarray([keep[c % len(keep)] for c in range(nc)])

    # R2: the MPAS driver packing, one fixture column per cell; MPAS's (nSoilLevels, nCells) soil pools.
    x0, ix0, slot = oracle._pack(rows)
    x, ix = cp.asarray(x0[pick]), cp.asarray(ix0[pick])
    soil = lambda name: [slot[f"{name}[{k}]"] for k in range(4)]  # noqa: E731
    pools = {name: cp.ascontiguousarray(x[:, soil(name.upper())].T) for name in ("smois", "sh2o")}
    pools["ivgtyp"], pools["isltyp"] = ix[:, 0].copy(), ix[:, 1].copy()
    provider = _Pools(cp, pools, FIXTURE_DT)
    session = SimpleNamespace(device_pools=provider)
    service = WrfHydroService(session, cells, namelist=str(namelist), start=r1.START, lsm=2)
    tables = oracle._tables()

    # R1: WRF's Noah on the same columns, the R1 seam on the same cells.
    params = pack_params(load_tables())
    device = {"ivgtyp": cp.asarray(fixture.ivgtyp[:, pick]), "isltyp": cp.asarray(fixture.isltyp[:, pick])}
    for field, value in fixture.inputs.items():
        if field not in ("sfcheadrt", "infxsrt", "soldrain"):
            device[field] = cp.ascontiguousarray(cp.asarray(value[..., pick]))
    for field in ("noahres", "reslin", "chklowq"):
        device[field] = cp.zeros((1, nc), cp.float32)
    device["smcrel"] = cp.zeros((4, 1, nc), cp.float32)
    device["ebal"] = cp.zeros((1, nc), cp.int32)
    driver = SimpleNamespace(fields=device, bldt_seconds=FIXTURE_DT)
    seam1 = attach(driver, cells, namelist=namelist, start_time=r1.START, dzs=FIXTURE_DZS, lsm=2,
                   output_dir=str(tmp_path / "out-r1"))

    first, worst = True, {}
    for cycle in range(4):
        # R1: lsm with WRF_HYDRO, then wrf_drv_HYDRO
        launch_noah(device, params, FIXTURE_DT, FIXTURE_DZS, isurban=FIXTURE_ISURBAN, isice=FIXTURE_ISICE,
                    xice_threshold=FIXTURE_XICE_THRESHOLD, itimestep=FIXTURE_ITIMESTEP, wrf_hydro=seam1.planes)
        seam1.exchange(device)
        # R2: the slot's planes (attaching at the first call), the driver, the soil back to the pools, the glue
        planes = service.planes(provider, {**pools})
        if first:
            assert set(planes) == {"sfcheadrt", "infxsrt", "soldrain"}
            first = False
        status = replay_driver_planes(x, ix, tables, planes, ncells=nc, start=0, count=nc)
        assert not cp.asnumpy(status).any()
        for name in ("smois", "sh2o"):
            pools[name][...] = x[:, soil(name.upper())].T
        service.step(SimpleNamespace(slot=None))
        for name in ("smois", "sh2o"):
            x[:, soil(name.upper())] = pools[name].T

        # the two routes on the same cells: the same words through the first cycle; after it the routes carry
        # the port's own ground-heat difference (GRDFLX/SSOIL, at most 2 ulp on one oracle column,
        # test_hex_noah_wrf_hydro_v842_gpu.KNOWN_ULP) forward, so later cycles are held within ROUTE_ULP
        pairs = [(name, cp.asnumpy(pools[name]), cp.asnumpy(device[name]).reshape(4, nc)) for name in ("smois", "sh2o")]
        pairs += [(name, cp.asnumpy(planes[name]), cp.asnumpy(seam1.planes[name]))
                  for name in ("sfcheadrt", "infxsrt", "soldrain")]
        pairs.append(("tsk", cp.asnumpy(x[:, slot["TSK"]]), cp.asnumpy(device["tsk"]).reshape(-1)))
        for name, got, want in pairs:
            if cycle == 0:
                assert got.tobytes() == want.tobytes(), (cycle, name, int(np.sum(got != want)))
            else:
                ulp = int(np.max(fp32_ulp_distance(got.reshape(-1), want.reshape(-1))))
                worst[name] = max(worst.get(name, 0), ulp)
                assert ulp <= ROUTE_ULP, (cycle, name, ulp)
        if cycle == 0:
            got, want = service.seam.routing.digest_arrays(), seam1.routing.digest_arrays()
            assert set(got) == set(want)
            for name in want:
                assert cp.asnumpy(got[name]).tobytes() == cp.asnumpy(want[name]).tobytes(), (cycle, name)

        # conservation across the exchange (R1's test's bounds)
        budget = service.seam.budget[-1]
        total = budget["soil_water_cells_m3"]
        assert abs(budget["soil_change_cells_exact_m3"] - budget["soil_change_grid_m3"]) <= 1e-12 * total, cycle
        cast = abs(budget["soil_change_cells_m3"] - budget["soil_change_cells_exact_m3"])
        assert cast <= budget["soil_cast_envelope_m3"] + 1e-12 * total, cycle
        runoff = budget["runoff_cells_m3"]
        assert abs(runoff - budget["runoff_grid_exact_m3"]) <= 1e-12 * max(runoff, 1e-9), cycle
        head_cells, head_grid = budget["head_cells_m3"], budget["head_grid_m3"]
        assert abs(head_cells - head_grid) <= 1e-12 * max(abs(head_grid), 1e-9), (cycle, head_cells, head_grid)

    assert provider.transactions == 4 and service.exchanges == 4
    assert any(b["runoff_cells_m3"] > 0.0 for b in service.seam.budget), "no runoff reached the routing"
    assert any(b["head_grid_m3"] > 0.0 for b in service.seam.budget), "no ponded head came back"
    print("R1 vs R2 max ulp after the first cycle:", worst)
    receipt = service.receipt()
    assert receipt["attached"] and receipt["exchanges"] == 4
