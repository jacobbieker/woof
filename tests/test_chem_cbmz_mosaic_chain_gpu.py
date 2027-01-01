"""The CBMZ_MOSAIC_4BIN (chem_opt = 7) process chain as the chem driver runs it.

The kernels are the Battelle/PNNL opt-in's, graded word for word against WRF v4.8.1 by their own parity tests
(test_wrfchem_pnnl_cbmz_parity, test_wrfchem_pnnl_mosaic*_parity, test_chem_gas_profile_cbmz_parity).  This file
grades the WIRING: the set and its shared rows' gating, the namelist door (refused by name without the opt-in), and
on a small synthetic domain the cold start then several steps of photolysis.ftuv, chem.cbmz and aerosol.mosaic.
"""
from __future__ import annotations

import hashlib
import tomllib
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu
from woof import chem_table, optin
from woof.core import chem_cbmz

REASON = optin.unavailable_reason("wrfchem_pnnl")
needs_optin = pytest.mark.skipif(REASON is not None, reason=f"opt-in rule: {REASON}")


def test_set_rows_and_gating():
    table = chem_table.load_sets(["cbmz_mosaic_4bin"])
    assert set(table.names) == set(chem_cbmz.package()) and len(table.rows) == 97
    assert set(table.processes) == {"emission.cbmz", "photolysis.ftuv", "drydep.wesely", "drydep.mosaic",
                                    "mixing.vertmx", "chem.cbmz", "aerosol.mosaic"}
    assert len(table.rows_for("emission.cbmz")) == 97 and len(table.rows_for("drydep.mosaic")) == 44
    assert [r.name for r in table.rows_for("photolysis.ftuv")] == ["o3"]
    assert len(table.rows_for("chem.cbmz")) == 53 and len(table.rows_for("aerosol.mosaic")) == 44
    # The shared rows keep every other selection exactly.
    for name in ("radm2", "radm2sorg", "gocart_simple", "cams_aq"):
        assert not {"chem.cbmz", "aerosol.mosaic"} & set(chem_table.load_sets([name]).processes), name
    for other in ("radm2sorg", "gocart_simple"):
        assert "one chem_opt package" in chem_cbmz._table_refusal(
            chem_table.load_sets(["cbmz_mosaic_4bin", other]), SimpleNamespace())


def test_runtime_values_are_registry_indices():
    names = ("p_so2", "p_isopo2", "p_so4_a01", "p_num_a04", "num_chem", "cfg_n2o5_hetchem")
    got = chem_cbmz.runtime_values(names, SimpleNamespace(n2o5_hetchem=2))
    assert got.tolist() == [2, 54, 55, 98, 98, 2]


test_runtime_values_are_registry_indices = needs_optin(test_runtime_values_are_registry_indices)

DOOR = (" chem_opt = 7, 7,\n chem_conv_tr = 0, 0,\n aer_ra_feedback = 0, 0,\n phot_opt = 3, 3,\n"
        " gas_drydep_opt = 1, 1,\n aer_drydep_opt = 1, 1,\n emiss_opt = 0, 0,\n n2o5_hetchem = 1,\n")


def _door(tmp_path, body):
    from test_namelist_door_rule import _import, _with_chem
    return _import(tmp_path, _with_chem(body))


def test_door_refuses_chem_opt_7_without_the_optin(tmp_path, monkeypatch):
    from woof.namelist_import import NamelistRefusal
    monkeypatch.setattr(optin, "unavailable_reason", lambda name, **kw: "the wrfchem_pnnl opt-in is off")
    with pytest.raises(NamelistRefusal) as caught:
        _door(tmp_path, DOOR)
    message = str(caught.value)
    assert "chem_opt = 7 (CBMZ_MOSAIC_4BIN) runs only in the Battelle/PNNL opt-in" in message
    assert "terms of use" in message and "opt-in is off" in message


@needs_optin
def test_door_maps_chem_opt_7(tmp_path):
    text, _ = _door(tmp_path, DOOR)
    shared = tomllib.loads(text)["shared"]
    assert shared["chem_sets"] == "cbmz_mosaic_4bin" and shared["n2o5_hetchem"] == 1
    assert not shared.get("chem_sources")
    # emiss_opt = 4 (ECBMZ_MOSAIC) enables each emitting row's first inventory.
    text, _ = _door(tmp_path, DOOR.replace(" emiss_opt = 0, 0,", " emiss_opt = 4, 4,\n kemit = 1,"))
    assert "edgar-v81" in tomllib.loads(text)["shared"]["chem_sources"]


@needs_optin
@pytest.mark.parametrize("key,value", [("gas_drydep_opt", 0), ("aer_drydep_opt", 0), ("emiss_opt", 3)])
def test_door_refuses_what_chem_opt_7_does_not_carry(tmp_path, key, value):
    from woof.namelist_import import NamelistRefusal
    with pytest.raises(NamelistRefusal, match=key):
        _door(tmp_path, DOOR.replace(f" {key} = {1 if key != 'emiss_opt' else 0}, {1 if key != 'emiss_opt' else 0},",
                                     f" {key} = {value}, {value},"))


def _run(steps, aq=False):
    import cupy as cp
    from test_chem_radm2sorg_chain_gpu import NX, NY, NZ, _column
    from woof.core.chem_context import ChemClock, ChemContext, allocation_shape, chem_processes
    from woof.core.chem_state import process_attr

    table = chem_table.load_sets(["cbmz_mosaic_4bin_aq" if aq else "cbmz_mosaic_4bin"])
    met = {k: cp.asarray(v) for k, v in _column().items()}
    met["exch_h"] = cp.full((NZ, NY, NX), np.float32(5.0))
    met["qi"] = cp.zeros((NZ, NY, NX), cp.float32)
    met.update({name: cp.full((NY, NX), value, dtype=cp.float32) for name, value in
                (("xlat", 45.0), ("xlong", 0.0), ("gsw", 640.0))})
    state = SimpleNamespace()
    state.w = cp.full((NZ + 1, NY, NX), np.float32(0.5))
    if aq:
        # a cloud on levels 1-2 (about 0.7-2 km), rain from it down
        met["qc"] = cp.zeros((NZ, NY, NX), cp.float32)
        met["qc"][1:3] = np.float32(3e-4)
        state.mp_wetscav = cp.zeros((5, NZ, NY, NX), cp.float32)
        state.mp_wetscav[0, 1:3] = np.float32(2e-4)
        state.mp_wetscav[1, :3] = np.float32(5e-4)
    for row in table.rows:
        setattr(state, row.state_attr, cp.full((NZ, NY, NX), np.float32(1e-16)))
    prep = SimpleNamespace(get=met.get)
    state.chem = SimpleNamespace(table=table, prep=prep)
    # Wesely and vertical mixing have their own parity tests; drydep.mosaic reads Wesely's aer_res.
    processes = [(k, m) for k, m in chem_processes(table) if k not in ("mixing.vertmx", "drydep.wesely")]
    diag = {}
    for _key, module in processes:
        for alloc in module.ALLOCATES:
            array = cp.zeros(allocation_shape(alloc, len(module.rows(table)), NZ, NY, NX), dtype=alloc.dtype)
            diag[alloc.name] = array
            setattr(state, process_attr(alloc), array)
    diag["wesely_aer_res_def"] = cp.full((NY, NX), np.float32(40.0))
    met["ust"] = cp.full((NY, NX), np.float32(0.35))
    ddvel = cp.zeros((len(table.rows), NY, NX), dtype=cp.float32)
    dt = 60.0
    cfg = SimpleNamespace(dt=dt, chemdt=0.0, kemit=1, photdt=0.0, aer_ra_feedback=0, aer_op_opt=0, cu_diag=0,
                          chem_sources="", n2o5_hetchem=1, emiss_opt=0, vertmix_onoff=1,
                          chem_sets="cbmz_mosaic_4bin_aq" if aq else "cbmz_mosaic_4bin", wetscav_onoff=1 if aq else 0,
                          mp_physics=2, aer_drydep_opt=1)

    def ctx_for(ktau):
        return ChemContext(state, cfg, table, prep=prep, physics_fields=met, diag=diag, ddvel=ddvel,
                           clock=ChemClock(gmt=12.0, julday=172, curr_secs=(ktau - 1) * dt, ktau=ktau, dt=dt))
    ctx = ctx_for(1)
    chem_cbmz.cold_start(ctx)
    hcl = cp.asnumpy(getattr(state, table.row("hcl").state_attr))
    assert (hcl > 1e-16).all()
    # Some aerosol to work on: sulfate, ammonium, sea salt and number in each section.
    for n, (mass, num) in enumerate(((0.5, 1e9), (2.0, 5e8), (1.0, 2e7), (0.5, 1e5)), start=1):
        for s in ("so4", "nh4", "na", "cl"):
            getattr(state, table.row(f"{s}_a0{n}").state_attr)[...] = np.float32(mass)
        getattr(state, table.row(f"num_a0{n}").state_attr)[...] = np.float32(num)
    for _key, module in processes:
        module.init(ctx)
    start = {r.name: cp.asnumpy(getattr(state, r.state_attr)).copy() for r in table.rows}
    for ktau in range(1, steps + 1):
        ctx = ctx_for(ktau)
        ddvel[...] = 0
        for _key, module in processes:
            module.step(ctx, dt, ktau)
    fields = {row.name: cp.asnumpy(getattr(state, row.state_attr)) for row in table.rows}
    fields.update({name: cp.asnumpy(diag[name]) for name in diag})
    fields["ddvel"] = cp.asnumpy(ddvel)
    return table, fields, start


@needs_optin
@pytest.mark.gpu
@requires_gpu
def test_cbmz_mosaic_chain_runs_and_repeats():
    table, a, start = _run(3)
    _table, b, _ = _run(3)
    for name in a:
        assert np.array_equal(a[name], b[name], equal_nan=True), name
    for row in table.rows:
        assert np.isfinite(a[row.name]).all() and (a[row.name] >= 0).all(), row.name
    for name in ("o3", "no2", "hno3", "so4_a01", "water_a02", "nh4_a03"):
        assert not np.array_equal(a[name], start[name]), name
    assert (a["ph_no2"] > 0).all()
    mosaic = [table.names.index(r.name) for r in table.rows_for("drydep.mosaic")]
    assert (a["ddvel"][mosaic] > 0).all() and (a["ddvel"][mosaic] <= 0.5).all()
    digest = hashlib.sha256()
    for name in sorted(a):
        digest.update(name.encode() + np.ascontiguousarray(a[name]).tobytes())
    print("cbmz_mosaic chain sha256", digest.hexdigest())


def _forecast(steps, sources="", monkeypatch=None, aq=False):
    """A short WRF-route forecast: test_chem_transport's moist bubble through woof.core.dycore.run_steps with
    chem_opt = 7's set, so the chem driver's cold start, prep, transport, vertical mixing, ledger and every
    process run as in a model step.  The bubble has no physics; Fast-TUV's latitude and longitude are handed in
    as the physics' published fields, and so are the surface planes Wesely deposition reads (a USGS land class per
    column); WRF's soil-model requirement (dep_init) is waived for the bubble, which has no land model."""
    import cupy as cp
    from test_chem_transport import _bubble_case
    from woof.core.dycore import run_steps

    # No PBL scheme: the dycore's LES closure mixes the chem rows (chem_vertmx.les_mixing).
    extra = dict(chem_sets="cbmz_mosaic_4bin_aq", mp_physics=2, wetscav_onoff=1, aer_drydep_opt=1) if aq else \
        dict(chem_sets="cbmz_mosaic_4bin")
    cfg, state = _bubble_case(chem_conv_tr=0, n2o5_hetchem=1, diff_opt=2, km_opt=2, chem_sources=sources, **extra)
    ny, nx = state.p.shape[1:]

    def plane(value, dtype=cp.float32):
        return cp.full((ny, nx), value, dtype)
    land = cp.asarray(np.resize(np.array([2, 7, 11, 14, 16, 19], np.int32), ny * nx).reshape(ny, nx))
    state.physics = SimpleNamespace(
        fields={"xlat": plane(45.0), "xlong": plane(0.0), "ust": plane(0.3), "rmol": plane(-0.01),
                "znt": plane(0.1), "tsk": plane(300.0), "gsw": plane(600.0), "vegfra": plane(50.0),
                "ivgtyp": land, "exch_h": cp.full(state.p.shape, 5.0, cp.float32)},
        noah_params=SimpleNamespace(lutype="USGS"),
        # the bubble has no physics driver; the microphysics' result is the dycore's own
        accept_microphysics=lambda result, dt=None: None)
    from datetime import datetime
    state.chem.start_time = datetime(2026, 6, 21, 12)
    table = state.chem.table
    for n in range(1, 5):
        for s in ("so4", "nh4"):
            getattr(state, table.row(f"{s}_a0{n}").state_attr)[...] = np.float32(1.0)
        getattr(state, table.row(f"num_a0{n}").state_attr)[...] = np.float32(10.0 ** (10 - 2 * n))
    from woof.core import chem_drydep_gas
    monkeypatch.setattr(chem_drydep_gas, "_require_soil", lambda value: None)
    run_steps(state, cfg, steps)
    return table, {row.name: cp.asnumpy(getattr(state, row.state_attr)) for row in table.rows}


@needs_optin
@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("sources", ["", "synthetic-anthro"])
def test_a_chem_opt_7_forecast_runs_and_repeats(sources, monkeypatch):
    table, a = _forecast(4, sources, monkeypatch)
    _table, b = _forecast(4, sources, monkeypatch)
    digest = hashlib.sha256()
    for row in table.rows:
        assert np.array_equal(a[row.name], b[row.name], equal_nan=True), row.name
        assert np.isfinite(a[row.name]).all() and (a[row.name] >= 0).all(), row.name
        digest.update(row.name.encode() + np.ascontiguousarray(a[row.name]).tobytes())
    assert (a["hcl"] > 1e-16).any() and (a["o3"] > 1e-3).any()
    print(f"chem_opt 7 forecast [{sources or 'no emissions'}] sha256", digest.hexdigest())


# ---- chem_opt 9 (CBMZ_MOSAIC_4BIN_AQ) ----------------------------------------------------------------------------

def test_aq_set_rows_and_gating():
    table = chem_table.load_sets(["cbmz_mosaic_4bin_aq"])
    assert set(table.names) == set(chem_cbmz.package(True)) and len(table.rows) == 133
    assert {"activation.mosaic", "cloudchem.mosaic", "wetdep.mosaic"} <= set(table.processes)
    # mixactivate mixes the aerosol, vertmx only the gases (dry_dep_driver.F:776-790)
    assert len(table.rows_for("mixing.vertmx")) == 53 and len(table.rows_for("activation.mosaic")) == 80
    seven = chem_table.load_sets(["cbmz_mosaic_4bin"])
    assert len(seven.rows_for("mixing.vertmx")) == 97 and "activation.mosaic" not in seven.processes


DOOR9 = DOOR.replace(" chem_opt = 7, 7,", " chem_opt = 9, 9,") + " cldchem_onoff = 1, 1,\n wetscav_onoff = 1, 1,\n"


@needs_optin
def test_door_maps_chem_opt_9_with_lin(tmp_path):
    from test_namelist_door_rule import INPUT_TEXT, _import
    text, _ = _import(tmp_path, INPUT_TEXT.replace("mp_physics = 10, 10", "mp_physics = 2, 2") + "&chem\n" + DOOR9 + "/\n")
    shared = tomllib.loads(text)["shared"]
    assert shared["chem_sets"] == "cbmz_mosaic_4bin_aq" and shared["wetscav_onoff"] == 1


@needs_optin
def test_wet_scavenging_needs_a_microphysics_with_fluxes():
    from woof.core import chem_mosaic_wetdep
    cfg = SimpleNamespace(chem_sets="cbmz_mosaic_4bin_aq", chem_sources="", wetscav_onoff=1, mp_physics=8)
    table = chem_table.load_sets(["cbmz_mosaic_4bin_aq"])
    assert "mp_physics = 8" in chem_mosaic_wetdep._table_refusal(table, cfg)
    for mp in (2, 40):
        cfg.mp_physics = mp
        assert chem_mosaic_wetdep._table_refusal(table, cfg) is None


@needs_optin
@pytest.mark.gpu
@requires_gpu
def test_cbmz_mosaic_aq_chain_runs_and_repeats():
    """chem_opt 9's chain: activation (mixactivate), cloud chemistry and wet scavenging with the rest."""
    optin.load("wrfchem_pnnl")
    from woof_wrfchem_pnnl import activate
    if activate.byo_reason():
        pytest.skip(activate.byo_reason())
    table, a, start = _run(4, aq=True)
    _table, b, _ = _run(4, aq=True)
    for name in a:
        assert np.array_equal(a[name], b[name], equal_nan=True), name
    for row in table.rows:
        assert np.isfinite(a[row.name]).all() and (a[row.name] >= 0).all(), row.name
    # the cloud activates aerosol into cloud-borne rows, and the rain takes some away
    assert any((a[f"so4_cw0{n}"] > 1e-10).any() for n in range(1, 5))
    assert (a["mosaic_cldfra"] > 0).any() and (a["mosaic_qndrop"] > 0).any()
    digest = hashlib.sha256()
    for name in sorted(a):
        digest.update(name.encode() + np.ascontiguousarray(a[name]).tobytes())
    print("cbmz_mosaic_aq chain sha256", digest.hexdigest())


@needs_optin
@pytest.mark.gpu
@requires_gpu
def test_a_chem_opt_9_forecast_with_lin_runs_and_repeats(monkeypatch):
    """chem_opt 9 on the moist bubble with Lin microphysics (mp_physics 2), whose wet-scavenging fluxes the wet
    scavenging reads."""
    optin.load("wrfchem_pnnl")
    from woof_wrfchem_pnnl import activate
    if activate.byo_reason():
        pytest.skip(activate.byo_reason())
    table, a = _forecast(4, "", monkeypatch, aq=True)
    _table, b = _forecast(4, "", monkeypatch, aq=True)
    digest = hashlib.sha256()
    for row in table.rows:
        assert np.array_equal(a[row.name], b[row.name], equal_nan=True), row.name
        assert np.isfinite(a[row.name]).all() and (a[row.name] >= 0).all(), row.name
        digest.update(row.name.encode() + np.ascontiguousarray(a[row.name]).tobytes())
    print("chem_opt 9 forecast sha256", digest.hexdigest())
