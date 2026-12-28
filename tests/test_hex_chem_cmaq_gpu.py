"""CMAQ's photolysis and gas chemistry on hex columns (woof.hex.chem_cmaq_hex).

The hex step must be, word for word, woof.cmaq's own routines (graded against the Fortran in
test_cmaq_photolysis_parity.py and test_cmaq_gas_parity.py) on MPAS-CMAQ's columns: heights above ground, dry
density, open sea below 20 m; whole steps accumulate, abort and restart return the clock."""
import datetime
import json
from pathlib import Path

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from woof.cmaq import gas, photolysis  # noqa: E402
from woof.hex import chem_cmaq_hex  # noqa: E402

OZONE = Path(__file__).resolve().parent / "data/oracles/cmaq/phot_cracmm2/ozone.dat"
START = datetime.datetime(2016, 7, 1, 11, 30)
NZ, NC, DT = 8, 7, 150.0
LAT, LON = np.linspace(-50.0, 65.0, NC), np.linspace(5.0, 355.0, NC)
INITIAL = {"O3": 0.04, "NO": 2e-3, "NO2": 6e-3, "CO": 0.15, "HCHO": 2e-3, "ISO": 1e-3, "HC3": 5e-3, "ECH4": 1.8,
           "H2O2": 1e-3, "ASO4J": 2.0}


def runtime(tmp_path, mode=None, extra=0, **block):
    path = tmp_path / "chemistry.json"
    initial = {k: v for k, v in INITIAL.items() if k in gas.mechanism().species}
    raw = {"schema": chem_cmaq_hex.SCHEMA, "cmaq": {"total_ozone": str(OZONE), "initial": initial, **block}}
    path.write_text(json.dumps(raw))
    rt = chem_cmaq_hex.HexCmaqChemistry(path, raw, "0" * 64, nlev=NZ, ncells=NC, offset=2, start_time=START, dt=DT,
                                        physics_mode=mode)
    rt.set_geometry(LAT, LON)
    scalars = cp.zeros((2 + len(rt.rows), NZ, NC + extra), cp.float32)
    chem_cmaq_hex.seed(rt, scalars)
    return rt, scalars


def columns(extra=0):
    rng = np.random.default_rng(3)
    ground = np.array([0.0, 0.0, 300.0, 1500.0, 10.0, 0.0, 700.0])
    z = ground + np.linspace(0.0, 1.0, NZ + 1)[:, None] ** 1.6 * 18000.0
    mid = 0.5 * (z[1:] + z[:-1])
    p = 101325.0 * np.exp(-mid / 7600.0)
    t = np.maximum(296.0 - 6.5e-3 * mid, 210.0) + rng.uniform(-3, 3, mid.shape)
    qc = np.where((mid < 4000.0) & (np.arange(NC) % 3 == 1), 3e-4, 0.0)
    qi = np.where((mid > 6000.0) & (mid < 11000.0) & (np.arange(NC) % 3 == 2), 4e-5, 0.0)
    out = {"temperature": t, "pressure": p, "rho_dry": p / (287.0 * t), "z_interface": z, "qv": 0.012 * np.exp(-mid / 2200.0),
           "qc": qc, "qr": 0.3 * qc, "qi": qi, "qs": 0.5 * qi, "qg": 0.0 * qi}
    return {k: cp.asarray(np.concatenate([a, a[:, :extra]], axis=1), cp.float32) for k, a in out.items()}


def fields():
    f = lambda *a, kind=cp.float32: cp.asarray(np.array(a).reshape(1, NC), kind)  # noqa: E731
    return {"xland": f(2, 2, 1, 1, 1, 2, 1), "ivgtyp": f(17, 17, 5, 10, 13, 17, 21, kind=cp.int32),
            "snowc": f(0, 0, 0, 1, 0, 0, 0), "xice": f(0, 0, 0, 0, 0, 0.5, 0), "tsk": f(*[290.0] * NC)}


def expected(rt, scalars, c, now, seconds, exact):
    """The same step written out from woof.cmaq."""
    g, z = fields(), c["z_interface"]
    up = lambda a: cp.ascontiguousarray(a.astype(cp.float32))  # noqa: E731
    rho, top = c["rho_dry"], z[1:] - z[:1]
    mid = cp.concatenate([top[:1] * np.float32(0.5), (top[1:] + top[:-1]) * np.float32(0.5)])
    rows = [scalars[2 + i].copy() for i in range(len(rt.rows))]
    solid = [i for i, p in enumerate(rt.mech.particle) if p and not exact]
    for i in solid:
        rows[i] = rows[i] * rho
    lon = np.where(LON.astype(np.float32) > 180.0, LON.astype(np.float32) - np.float32(360.0), LON.astype(np.float32))
    lat, lon = cp.asarray(LAT, cp.float32), cp.asarray(lon, cp.float32)
    light = photolysis.sky(start=START, now=now, seconds=seconds, lat=lat, lon=lon, landuse=g["ivgtyp"].reshape(-1),
                           snow=g["snowc"].reshape(-1), seaice=g["xice"].reshape(-1), corrected=not exact)
    middle = now + datetime.timedelta(seconds=seconds // 2)
    ozone = photolysis.total_ozone(photolysis.TotalOzone(OZONE), middle, lat, lon)
    from woof.core.rrtmgp import cal_cldfra1
    cloud = up(cal_cldfra1(*(up(c[k].T) for k in ("qv", "qc", "qi", "qs", "temperature", "pressure"))).T)
    at = rt.mech.species.index
    j, _ = photolysis.rates("cracmm2", light, now=now, height=up(z[0]), column_ozone=ozone, temperature=c["temperature"],
                            density=rho, zmid=mid, ztop=up(top), ozone=rows[at("O3")], no2=rows[at("NO2")], cloud=cloud,
                            corrected=not exact, **{k: c[k] for k in ("qc", "qi", "qr", "qs", "qg")})
    gas.step(rt.mech, rows, temperature=c["temperature"], pressure=c["pressure"], qv=c["qv"], density=rho,
             water=cp.asarray([1, 1, 0, 0, 0, 1, 0], cp.float32), ice=up(g["xice"].reshape(-1)), photolysis=j,
             surface=cp.zeros((len(rt.mech.surface), NZ, NC), cp.float32), seconds=seconds, keep_clock=not exact)
    for i in solid:
        rows[i] = rows[i] / rho
    return cp.asnumpy(cp.stack(rows))


@pytest.mark.parametrize("mode", [None, "exact"])
def test_hex_step_is_cmaqs_routines_on_mpas_columns(tmp_path, mode):
    rt, scalars = runtime(tmp_path, mode)
    assert set(rt.fixes.values()) == {mode is None}
    c = columns()
    want = expected(rt, scalars, c, START, 150, mode == "exact")
    rt.step(scalars, c, dt=DT, elapsed_seconds=DT, physics_fields=fields())
    rt.commit()
    got = cp.asnumpy(scalars[2:])
    assert got.tobytes() == want.tobytes()
    assert np.isfinite(got).all() and (got >= 0).all()
    assert not cp.asnumpy(scalars[:2]).any()
    ho = got[rt.mech.species.index("HO")]
    light = photolysis.sky(start=START, now=START, seconds=150, lat=rt.lat, lon=rt.lon,
                           landuse=fields()["ivgtyp"].reshape(-1), snow=fields()["snowc"].reshape(-1),
                           seaice=fields()["xice"].reshape(-1))
    sun = cp.asnumpy(light["coszen"])
    assert ho[0, sun.argmax()] > 10.0 * ho[0, sun.argmin()], "no photochemistry"


def test_storage_wider_than_the_mesh_gives_the_same_words(tmp_path):
    rt, scalars = runtime(tmp_path)
    rt.step(scalars, columns(), dt=DT, elapsed_seconds=DT, physics_fields=fields())
    wide, more = runtime(tmp_path, extra=1)
    beyond = more[:, :, NC:].copy()
    wide.step(more, columns(extra=1), dt=DT, elapsed_seconds=DT, physics_fields=fields())
    assert cp.asnumpy(more[:, :, :NC]).tobytes() == cp.asnumpy(scalars).tobytes()
    assert bool((more[:, :, NC:] == beyond).all())
    a, b = rt.products(scalars, columns()), wide.products(more, columns(extra=1))
    assert set(a) == set(rt.receipt()["products"]) and all(bool((a[k] == b[k]).all()) for k in a)


def test_interval_abort_and_restart(tmp_path):
    rt, scalars = runtime(tmp_path, chemistry_interval=2 * DT)
    c, before = columns(), scalars.copy()
    want = expected(rt, scalars, c, START, 300, False)
    rt.step(scalars, c, dt=DT, elapsed_seconds=DT, physics_fields=fields())
    rt.abort()
    rt.step(scalars, c, dt=DT, elapsed_seconds=DT, physics_fields=fields())
    rt.commit()
    assert bool((scalars == before).all())
    again, _ = runtime(tmp_path, chemistry_interval=2 * DT)
    again.restore_payload(json.loads(json.dumps(rt.restart_payload())))
    again.step(scalars, c, dt=DT, elapsed_seconds=2 * DT, physics_fields=fields())
    assert cp.asnumpy(scalars[2:]).tobytes() == want.tobytes()
    other, _ = runtime(tmp_path, "exact", chemistry_interval=2 * DT)
    with pytest.raises(ValueError, match="physics mode"):
        other.restore_payload(rt.restart_payload())


def test_missing_surface_fields_and_broken_seconds_are_refused(tmp_path):
    rt, scalars = runtime(tmp_path)
    short = {k: v for k, v in fields().items() if k != "ivgtyp"}
    with pytest.raises(ValueError, match="ivgtyp"):
        rt.step(scalars, columns(), dt=DT, elapsed_seconds=DT, physics_fields=short)
    raw = {"cmaq": {"total_ozone": 300}}
    with pytest.raises(ValueError, match="whole seconds"):
        chem_cmaq_hex.HexCmaqChemistry(tmp_path / "x.json", raw, "0", nlev=NZ, ncells=NC, offset=0, start_time=START, dt=7.5)


def test_the_radiations_cloud_fraction_is_used(tmp_path):
    from types import SimpleNamespace
    rt, _ = runtime(tmp_path)
    c, cover = columns(), cp.full((NZ, 1, NC), 0.25, cp.float32)
    rt.bind_seam(SimpleNamespace(_driver=SimpleNamespace(cldfra=cover, call_counts={"radiation": 3})))
    assert bool((rt._cloud(fields(), c) == 0.25).all())
    # resumed between radiation calls: the driver starts from zeros, the checkpoint holds the last call's words
    again, _ = runtime(tmp_path)
    again.restore_payload(rt.restart_payload())
    driver = SimpleNamespace(cldfra=cp.zeros_like(cover), call_counts={"radiation": 3})
    again.bind_seam(SimpleNamespace(_driver=driver))
    assert bool((again._cloud(fields(), c) == 0.25).all())
    driver.call_counts["radiation"] = 4
    assert not bool(again._cloud(fields(), c).any())
    rt.bind_seam(SimpleNamespace(_driver=SimpleNamespace(cldfra=None)))
    assert float(rt._cloud(fields(), c).max()) > 0.0


def test_exact_mode_names_the_particles_unit_in_the_history(tmp_path):
    rt, _ = runtime(tmp_path, "exact")
    meta = json.loads(chem_cmaq_hex.history_metadata(rt.path, rt.raw, "0"))
    assert {r["units"] for r in meta["rows"]} == {"ppmv", "ug m-3"}
    chem_cmaq_hex.declare(rt.path, rt.raw)
    assert chem_cmaq_hex.history_units("aso4j") == "ug m-3"
