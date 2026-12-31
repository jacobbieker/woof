"""The RADM2 / RADM2SORG process chain as the chem driver runs it.

The kernels are graded word for word against WRF v4.7.1 by their own parity
tests (test_chem_radm2_wrf471_parity, test_chem_sorgam_*_wrf471_parity,
test_chem_ftuv_wrf471_parity, test_chem_radm2_emiss_wrf471_parity).  This
file grades the WIRING: the process modules in CHEM_STEP_ORDER on a small
synthetic domain (the cold starts, then several steps of emission.radm2,
photolysis.ftuv, drydep.sorgam, chem.radm2 and aerosol.sorgam plus the PM
sums), and the CPU-only parts: the sets, the shared rows' gating, the chem
clock and the door's refusals.
"""
from __future__ import annotations

import hashlib
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu
from woof import chem_table
from woof.core import chem_radm2

NZ, NY, NX = 24, 2, 3
#: sha256 of every array after the cold starts and four steps, equal on
#: pb's CUDA (RTX A6000) and the mac's Metal.
CHAIN_SHA256 = "b5db957cf98a4a614cea8a489786c0ce7de8fdcf9554f97fb1aa01096c0fe3b3"
#: The same with bio_emiss_opt = 1 (emission.biogenic, bioemdt = 2 minutes:
#: recomputed at steps 1, 2 and 4), on the land classes of LAND.
CHAIN_BIO_SHA256 = "f274ccf1f813ebe139c0a5896c028b0c94f8a2a113b9d61e5315d45c19399483"
#: USGS classes of the (NY, NX) columns: deciduous broadleaf, dryland
#: cropland, grassland / evergreen needleleaf, water, cropland/grassland.
LAND = ((11, 2, 7), (14, 16, 5))


def test_sets_rows_and_gating():
    radm2 = chem_table.load_sets(["radm2"])
    sorg = chem_table.load_sets(["radm2sorg"])
    assert len(radm2.rows) == 42 and len(sorg.rows) == 80
    assert [r.name for r in radm2.rows_for("photolysis.ftuv")] == ["o3"]
    assert len(sorg.rows_for("chem.radm2")) == 42
    assert [r.name for r in sorg.rows_for("aerosol.sorgam")][:4] == ["sulf", "hno3", "nh3", "hcl"]
    assert len(sorg.rows_for("drydep.sorgam")) == 38
    assert not radm2.rows_for("aerosol.sorgam")
    for table in (radm2, sorg):
        assert not {"chem.sulfur", "emission.inventory", "drydep.gocart",
                    "wetdep.ls", "optics.gocart"} & set(table.processes)
        assert not table.diagnostics
    numbers = [r for r in sorg.rows if r.units == "kg-1"]
    assert [r.name for r in numbers] == ["nu0", "ac0", "corn"]
    # The shared rows keep every pre-RADM2 selection exactly.
    gocart = chem_table.load_sets(["gocart_simple"])
    assert "chem.radm2" not in gocart.processes
    # sulfur's own four, then the prescribed background oxidants it reads.
    assert [r.name for r in gocart.rows_for("chem.sulfur")] == [
        "so2", "sulf", "dms", "msa", "backg_oh", "backg_h2o2", "backg_no3"]
    cams = chem_table.load_sets(["cams_aq"])
    assert set(cams.processes) == {"emission.inventory", "drydep.wesely", "mixing.vertmx"}


def test_number_rows_ledger_counts_particles():
    from woof.core.chem_driver import _kg_per_unit

    row = chem_table.catalog().species["nu0"]
    assert _kg_per_unit(row) == 1.0


@pytest.mark.parametrize("other", ["gocart_simple", "dust", "cams_aq", "smoke"])
def test_radm2_runs_alone(other):
    for sets in (["radm2sorg", other], ["radm2", other]):
        reason = chem_radm2._table_refusal(chem_table.load_sets(sets), SimpleNamespace())
        assert "one chem_opt package" in reason


def test_sorgam_refuses_a_second_pm_writer():
    from woof.core import chem_sorgam
    assert "PM2_5_DRY" in chem_sorgam._table_refusal(
        chem_table.load_sets(["radm2sorg", "dust"]))
    assert chem_sorgam._table_refusal(chem_table.load_sets(["radm2sorg"])) is None


def test_smoke_velocity_fallback_skips_sorgam_rows():
    """aer_drydep_opt = 111's smoke velocity must not replace drydep.sorgam's."""
    table = chem_table.load_sets(["radm2sorg"])
    row = table.row("so4aj")
    assert row.drydep is None
    assert any(k.startswith("drydep.") and row.acts_in(k, table.sets) for k in row.processes)


def test_cams_sulphate_never_fills_the_radm2_gas_sulf():
    radm2 = chem_table.load_sets(["radm2"], ["cams-global"])
    assert radm2.row("sulf").boundary == ()
    assert [r["source"] for r in radm2.row("o3").boundary] == ["cams-global", "cams-reanalysis"]
    gocart = chem_table.load_sets(["gocart_simple"], ["cams-global"])
    assert gocart.row("sulf").boundary


def test_chem_clock_is_wrfs():
    """chem_driver.F:366-417 with last_chem_time = start - dt
    (chemics_init.F:2070-2073): ktau 1 runs over dt, ktau 2 over 2 dt (the
    adaptive branch never recorded ktau 1), then dt; with chemdt = 2 min
    and dt = 45 s the mechanism runs where the next 120 s boundary falls in
    the step, over the time since the last such step."""
    def run(chemdt, dt, steps):
        diag = {"radm2_last_chem_secs": np.full((1, 1), -dt)}
        chem = SimpleNamespace(radm2_last_chem_host=-dt)
        out = []
        for ktau in range(1, steps + 1):
            ctx = SimpleNamespace(
                state=SimpleNamespace(chem=chem), diag=diag,
                cfg=SimpleNamespace(chemdt=chemdt),
                clock=SimpleNamespace(curr_secs=(ktau - 1) * dt))
            go, dtc = chem_radm2.chem_step_clock(ctx, dt, ktau)
            out.append((go, dtc) if go else None)
        return out
    assert run(0.0, 60.0, 4) == [(True, 60.0), (True, 120.0), (True, 60.0), (True, 60.0)]
    got = run(2.0, 45.0, 8)
    assert [g is not None for g in got] == [True, False, True, False, False, True, False, True]
    assert [g[1] for g in got if g] == [45.0, 135.0, 135.0, 90.0]


def _decay(x):
    """exp(-x) to within a few percent from + - * / only: the host libm's
    exp differs between macOS and Linux, and the column must be the same
    bytes on every host for the backends to be compared."""
    x = np.asarray(x, dtype=np.float64) / 4.0
    r = 1.0 / (1.0 + x + x * x / 2.0 + x * x * x / 6.0)
    return r * r * r * r


def _column():
    """A mid-latitude summer column, noon UTC at 0 E: float32 (nz, ny, nx)."""
    z_w = (np.arange(NZ + 1, dtype=np.float64) * (16000.0 / NZ)).astype(np.float32)
    z = (0.5 * (z_w[1:].astype(np.float64) + z_w[:-1])).astype(np.float32)
    t = (295.0 - 6.5e-3 * np.minimum(z.astype(np.float64), 11000.0)).astype(np.float32)
    p = (101325.0 * _decay(z / 7600.0)).astype(np.float32)
    p_w = (101325.0 * _decay(z_w / 7600.0)).astype(np.float32)
    t_w = np.concatenate([t[:1], 0.5 * (t[1:].astype(np.float64) + t[:-1]), t[-1:]]).astype(np.float32)
    qv = (0.012 * _decay(z / 2500.0)).astype(np.float32)
    dry = p / (287.04 * t * (1.0 + 0.608 * qv))
    def grid(a):
        return np.ascontiguousarray(np.broadcast_to(a[:, None, None], (a.size, NY, NX)), np.float32)
    return {"z_at_w": grid(z_w), "z": grid(z), "t_phy": grid(t), "p_phy": grid(p),
            "p8w": grid(p_w), "t8w": grid(t_w), "qv": grid(qv),
            "qc": grid(np.where((z > 1000) & (z < 1500), 2e-4, 0.0).astype(np.float32)),
            "alt": grid((1.0 / dry).astype(np.float32)),
            "rho": grid((dry * (1.0 + qv)).astype(np.float32)),
            "dz8w": grid(np.diff(z_w).astype(np.float32))}


#: Typical rural-to-polluted mixing ratios (ppmv) for the gases the test
#: starts above epsilc; the rest start at the floor.
GAS_START = {"o3": 0.04, "no2": 0.008, "no": 0.004, "co": 0.15, "so2": 0.003,
             "hcho": 0.002, "ald": 0.001, "hc3": 0.004, "hc5": 0.002, "eth": 0.002,
             "olt": 5e-4, "oli": 3e-4, "tol": 1e-3, "xyl": 7e-4, "iso": 5e-4,
             "h2o2": 1e-3, "hno3": 1e-3, "nh3": 0.004, "pan": 3e-4}


def _run(steps, feedback=0, bio=0):
    import cupy as cp
    from woof.core.chem_context import (ChemAllocation, ChemClock, ChemContext,
                                        allocation_shape, chem_processes)
    from woof.core.chem_state import process_attr

    table = chem_table.load_sets(["radm2sorg"])
    met = {k: cp.asarray(v) for k, v in _column().items()}
    met.update({name: cp.full((NY, NX), value, dtype=cp.float32) for name, value in
                (("ust", 0.35), ("rmol", -0.01), ("znt", 0.1), ("pblh", 1200.0),
                 ("xlat", 45.0), ("xlong", 0.0), ("gsw", 640.0))})
    met["ivgtyp"] = cp.asarray(np.array(LAND, dtype=np.int32))
    state = SimpleNamespace()
    # The land-use dataset emission.biogenic reads (the surface scheme's).
    state.physics = SimpleNamespace(noah_params=SimpleNamespace(lutype="USGS"))
    for row in table.rows:
        setattr(state, row.state_attr, cp.full((NZ, NY, NX), np.float32(1e-16)))
    prep = SimpleNamespace(get=met.get)
    state.chem = SimpleNamespace(table=table, prep=prep)
    processes = [(k, m) for k, m in chem_processes(table)
                 if k not in ("drydep.wesely", "mixing.vertmx")]
    diag = {}
    for _key, module in processes:
        for alloc in module.ALLOCATES:
            array = cp.zeros(allocation_shape(alloc, len(module.rows(table)), NZ, NY, NX),
                             dtype=alloc.dtype)
            diag[alloc.name] = array
            setattr(state, process_attr(alloc), array)
    # drydep.wesely's aerodynamic resistance from 2 m, which sorgam_depdriver reads.
    diag["wesely_aer_res_def"] = cp.full((NY, NX), np.float32(40.0))
    ddvel = cp.zeros((len(table.rows), NY, NX), dtype=cp.float32)
    dt = 60.0
    cfg = SimpleNamespace(dt=dt, chemdt=0.0, kemit=1, vertmix_onoff=1, photdt=0.0,
                          aer_ra_feedback=feedback, aer_op_opt=1, cu_diag=0, chem_sources="",
                          start_time=datetime(2026, 6, 21, 12),
                          bio_emiss_opt=bio, bioemdt=2.0)

    def ctx_for(ktau):
        return ChemContext(state, cfg, table, prep=prep, physics_fields=met, diag=diag,
                           ddvel=ddvel, clock=ChemClock(gmt=12.0, julday=172,
                                                        curr_secs=(ktau - 1) * dt,
                                                        ktau=ktau, dt=dt))
    ctx = ctx_for(1)
    import woof.core.chem_sorgam as sorgam
    # The driver's cold start (chem_driver._cold_start): WRF's background
    # gas profile, then the SORGAM aerosol start, in CHEM_STEP_ORDER.
    chem_radm2.cold_start(ctx)
    from woof.core.chem_gas_profile import radm2_background_profile
    want = radm2_background_profile(_column()["z_at_w"], chem_opt=2)
    for name in ("ket", "hc8", "ho2"):
        assert np.array_equal(cp.asnumpy(getattr(state, table.row(name).state_attr)),
                              want[name]), name
    assert float(cp.asnumpy(diag["radm2_last_chem_secs"])[0, 0]) == -dt
    for name, value in GAS_START.items():
        getattr(state, table.row(name).state_attr)[...] = np.float32(value)
    sorgam.cold_start(ctx)
    for _key, module in processes:
        module.init(ctx)
    o3_start = cp.asnumpy(getattr(state, table.row("o3").state_attr)).copy()
    for ktau in range(1, steps + 1):
        ctx = ctx_for(ktau)
        ddvel[...] = 0
        for _key, module in processes:
            module.step(ctx, dt, ktau)
        sorgam.refresh_output(state)
    fields = {row.name: cp.asnumpy(getattr(state, row.state_attr)) for row in table.rows}
    fields.update({name: cp.asnumpy(diag[name]) for name in diag})
    fields["ddvel"] = cp.asnumpy(ddvel)
    return table, fields, o3_start


@pytest.mark.gpu
@requires_gpu
def test_radm2sorg_chain_runs_and_repeats():
    table, a, o3_start = _run(4)
    _table, b, _ = _run(4)
    for name in a:
        assert np.array_equal(a[name], b[name], equal_nan=True), name
    for row in table.rows:
        assert np.isfinite(a[row.name]).all() and (a[row.name] >= 0).all(), row.name
    assert not np.array_equal(a["o3"], o3_start)
    assert (a["nu0"] >= 1e7).all()
    pm = a["sorgam_pm2_5_dry"]
    assert (pm > 0).all() and np.isfinite(pm).all()
    assert (a["sorgam_pm10"] >= pm).all()
    aer = [table.row(n) for n in chem_table.load_sets(["radm2sorg"]).names
           if table.row(n).phase == "aerosol" and n != "sulf"]
    planes = a["ddvel"][[table.names.index(r.name) for r in aer]]
    assert (planes > 0).all() and (planes <= 0.5).all()
    assert np.isfinite(a["ph_no2"]).all() and (a["ph_no2"] > 0).all()
    digest = hashlib.sha256()
    for name in sorted(a):
        if name in ("bio_e_bio", "megan_e_bio", "beis_ebio"):
            # emission.biogenic's and emission.megan's flux planes: all zero
            # with bio_emiss_opt = 0, and not part of the digest pinned
            # before the processes existed.
            assert not a[name].any()
            continue
        digest.update(name.encode() + np.ascontiguousarray(a[name]).tobytes())
    # The same bytes on CUDA and Metal (the column is host-independent).
    print("radm2sorg chain sha256", digest.hexdigest())
    assert digest.hexdigest() == CHAIN_SHA256


@pytest.mark.gpu
@requires_gpu
def test_radm2sorg_chain_with_biogenics_runs_and_repeats():
    """bio_emiss_opt = 1 in the chain: emission.biogenic after emission.radm2
    adds isoprene over the vegetated columns and nothing over water, and the
    run repeats byte for byte.  The kernel is graded against WRF by
    test_chem_bioemi_wrf481_parity."""
    table, a, _ = _run(4, bio=1)
    _table, b, _ = _run(4, bio=1)
    for name in a:
        assert np.array_equal(a[name], b[name], equal_nan=True), name
    _table, off, _ = _run(4)
    flux = a["bio_e_bio"]
    from woof.core.chem_bioemi import ROWS
    iso = flux[ROWS.index("iso")]
    assert iso[0, 0] > 0 and iso[1, 0] > 0      # deciduous, needleleaf forest
    assert (flux[:, 1, 1] == 0).all()           # water
    assert a["iso"][0, 0, 0] > off["iso"][0, 0, 0]
    assert a["iso"][0, 1, 1] == off["iso"][0, 1, 1]
    for row in table.rows:
        assert np.isfinite(a[row.name]).all() and (a[row.name] >= 0).all(), row.name
    digest = hashlib.sha256()
    for name in sorted(a):
        if name in ("megan_e_bio", "beis_ebio"):
            # emission.megan's and emission.beis's flux planes: all zero with bio_emiss_opt = 1,
            # and not part of the digest pinned before the process existed.
            assert not a[name].any()
            continue
        digest.update(name.encode() + np.ascontiguousarray(a[name]).tobytes())
    print("radm2sorg chain with biogenics sha256", digest.hexdigest())
    assert digest.hexdigest() == CHAIN_BIO_SHA256


def test_number_rows_take_the_number_moment_health_ceiling():
    from woof.core.health import rule_for_field
    assert rule_for_field("chem_ac0").upper == 1.0e15
    assert rule_for_field("chem_so4aj").upper == 1.0e9
    assert rule_for_field("chem_o3").upper == 1.0e9


@pytest.mark.gpu
@requires_gpu
def test_profile_inflow_is_wrfs_boundary_value_on_each_side():
    """have_bcs_chem false: every RADM2SORG row's inflow is WRF's own
    bdy_chem_value / bdy_chem_value_sorgam on the outermost row's heights
    (rows with an enabled boundary source keep the source)."""
    import cupy as cp
    from woof.core.chem_gas_profile import radm2_boundary_value, sorgam_boundary_value
    from woof.core.chem_transport import RGASUNIV, _profile_inflow

    table = chem_table.load_sets(["radm2sorg"])
    col = _column()
    met = {k: cp.asarray(v) for k, v in col.items()}
    chem = SimpleNamespace(table=table, prep=SimpleNamespace(get=met.get))
    state = SimpleNamespace(chem=chem)
    rows = table.transported
    profile = _profile_inflow(state, SimpleNamespace(specified=True), rows)
    assert sorted(profile) == list(range(len(rows)))
    z = col["z"][:, :, 0]
    gases = radm2_boundary_value(z, chem_opt=2)
    west = {rows[i].name: cp.asnumpy(sides[0]) for i, sides in profile.items()}
    assert np.array_equal(west["o3"], gases["o3"]) and np.array_equal(west["hcl"], gases["hcl"])
    conv = (col["p_phy"][:, :, 0] / RGASUNIV / col["t_phy"][:, :, 0]).astype(np.float32)
    aer = sorgam_boundary_value(z, col["alt"][:, :, 0], conv)
    assert np.array_equal(west["nu0"], aer["nu0"]) and np.array_equal(west["so4aj"], aer["so4aj"])
    assert (west["nu0"] > 1e7).all()
    # A CAMS-enabled run keeps CAMS's inflow for the CAMS rows.
    cams = chem_table.load_sets(["radm2sorg"], ["cams-global"])
    chem2 = SimpleNamespace(table=cams, prep=chem.prep)
    got = _profile_inflow(SimpleNamespace(chem=chem2), SimpleNamespace(specified=True), cams.transported)
    names = {cams.transported[i].name for i in got}
    assert "o3" not in names and "co" not in names and "ho2" in names and "nu0" in names
