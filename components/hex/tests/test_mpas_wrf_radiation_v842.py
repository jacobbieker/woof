"""WRF's ra_sw_eclipse and ghg_input on the MPAS-A v8.4.2 suite route (woof/hex/mpasphys/wrf_radiation_v842.py).

* both are off unless ``--physics`` names them, and a run without them has no new receipt entry;
* ``ra_sw_eclipse=0`` changes nothing, ``ghg_input=0`` and bad values are refused by name, and so are runs whose
  radiation would never read them (no RRTMG, MPAS's own Fortran RRTMG, FARMS beside the eclipse, the RRFS table)
  and either key in an MPAS namelist;
* the gases are WRF's read_CAMgases at the MPAS clock's year and WRF's REAL(4) julian, and the eclipse hour is
  module_ra_eclipse.F's;
* on the device: the shortwave and longwave slots give the same words with the keys' inputs at MPAS's own values
  (no eclipse, MPAS's gases), the shortwave's solar input is ``solcon * (1 - obscur)`` per column, the CAMtr gases
  move the fluxes, and the slot binding hands the slots the obscuration and the gases.
"""
from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex.mpasphys import wrf_radiation_v842 as wrfrad


def _route(*physics, suite="mesoscale_reference", namelist=None):
    from woof.hex.mpasphys.forecast_v842 import native_route
    return native_route(SimpleNamespace(physics_namelist=namelist, physics_suite=None if namelist else suite,
                                        physics=list(physics) or None))[0]


# ---------------------------------------------------------------------------
# the keys
# ---------------------------------------------------------------------------
def test_off_by_default_and_on_with_the_keys():
    plain = _route()
    assert plain.wrf_radiation is None and "wrf_radiation" not in plain.receipt()
    assert _route("ra_sw_eclipse=0").wrf_radiation is None
    eclipse = _route("ra_sw_eclipse=1")
    assert eclipse.wrf_radiation == wrfrad.WrfRadiationInputs(eclipse=True, ghg=False)
    assert eclipse.receipt()["wrf_radiation"] == {"ra_sw_eclipse": 1}
    both = _route("ra_sw_eclipse=1", "ghg_input=1")
    receipt = both.receipt()["wrf_radiation"]
    assert receipt["ra_sw_eclipse"] == 1 and receipt["ghg_input"] == 1
    assert receipt["ghg_source"]["file"] == "CAMtr_volume_mixing_ratio.SSP245"
    # Not Registry options: neither reaches the native namelist.
    for config in (eclipse, both):
        assert not {"ra_sw_eclipse", "ghg_input"} & {k.casefold() for k in config.options}


@pytest.mark.parametrize("physics,match", [
    (("ghg_input=0",), "year-curve gases"),
    (("ra_sw_eclipse=2",), "0 or 1"),
    (("ghg_input=yes",), "integer, 0 or 1"),
    (("ra_sw_eclipse=1", "config_radt_sw_scheme=off"), "dims the RRTMG shortwave"),
    (("ra_sw_eclipse=1", "config_radt_sw_scheme=cam_sw"), "dims the RRTMG shortwave"),
    (("ra_sw_eclipse=1", "config_radt_sw_backend=native-cpu"), "needs radiation_sw on hex-cuda"),
    (("ra_sw_eclipse=1", "config_farms_sw_backend=hex-cuda"), "farms_sw service"),
    (("ra_sw_eclipse=1", "config_swint_backend=hex-cuda"), "swint_sw service"),
    (("ghg_input=1", "config_radt_lw_scheme=cam_lw"), "radiation_lw is 'cam_lw'"),
    (("ghg_input=1", "config_radt_lw_backend=native-cpu"), "needs radiation_lw on hex-cuda"),
    (("ghg_input=1", "config_radt_lw_scheme=off", "config_radt_sw_scheme=off"), "no radiation"),
])
def test_refused_by_name_where_nothing_reads_them(physics, match):
    with pytest.raises(ValueError, match=match):
        _route(*physics)


def test_ghg_with_one_rrtmg_side_runs_on_that_side():
    config = _route("ghg_input=1", "config_radt_sw_scheme=off")
    assert config.wrf_radiation.ghg and not config.wrf_radiation.eclipse


def test_a_namelist_group_cannot_carry_them(tmp_path):
    for key in ("ra_sw_eclipse", "ghg_input"):
        path = tmp_path / f"{key}.atmosphere"
        path.write_text(f"&physics\n config_physics_suite='mesoscale_reference'\n {key}=1\n/\n")
        with pytest.raises(ValueError, match=f"--physics {key}=1"):
            _route(namelist=path)


def test_rrfs_table_refuses_them():
    config = SimpleNamespace(table_key="rrfs", selectors={}, backends={}, active=lambda slot: True)
    with pytest.raises(ValueError, match="rrfs table"):
        wrfrad.configure(config, {"ghg_input": "1"})


# ---------------------------------------------------------------------------
# what the slots are handed
# ---------------------------------------------------------------------------
def _session(stamp, **config):
    return SimpleNamespace(arguments=SimpleNamespace(calendar={"current_date": stamp}),
                           config=SimpleNamespace(wrf_radiation=wrfrad.WrfRadiationInputs(**config)))


def test_gases_are_read_camgases_at_the_clock_and_wrf_julian():
    from woof.core.camtr_gases import camtr_trace_gases
    from woof.core.wrf_radiation_clock import wrf_calendar_scalars
    session = _session("2024-04-08_18:30:00", ghg=True)
    gases = wrfrad.camtr_gases(session)
    julian = wrf_calendar_scalars(datetime(2024, 4, 8, 18, 30), 0.0)[0]
    assert julian == np.float32(98 + 18.5 / 24)
    assert gases == camtr_trace_gases(2024, julian)
    assert 400e-6 < gases["co2"] < 440e-6
    # The longwave keeps MPAS's O2, CFC-22 and CCl4; the CAMtr gases take their slots.
    lw = wrfrad.lw_gases(gases)
    assert lw == (gases["co2"], gases["ch4"], gases["n2o"], .209488, gases["cfc11"], gases["cfc12"], .169e-9, .093e-9)
    assert wrfrad.lw_gases(None) == wrfrad.MPAS_LW_GASES == (379.e-6, 1774.e-9, 319.e-9, .209488, .251e-9,
                                                            .538e-9, .169e-9, .093e-9)


def test_eclipse_hour_is_module_ra_eclipse():
    f = np.float32
    assert wrfrad.wrf_eclipse_hour(f(18), f(0), f(30)) == f(18.5)
    # module_ra_eclipse.F:150-156: MOD(xtime+radt, 1440), and less 24 past midnight.
    assert wrfrad.wrf_eclipse_hour(f(23), f(1440 * 2 + 90), f(15)) == f(f(23) + f(105) / f(60)) - f(24)
    assert wrfrad.wrf_eclipse_hour(f(0), f(-30), f(15)) == f(f(-15) / f(60))


# ---------------------------------------------------------------------------
# the slots on the device
# ---------------------------------------------------------------------------
NZ, NC = 24, 8
LAT_DEG = np.linspace(-50.0, 60.0, NC)
LON_DEG = np.linspace(-170.0, 170.0, NC)


def _sounding(cp):
    z = np.linspace(0.0, 20000.0, NZ + 1)
    zm = 0.5 * (z[1:] + z[:-1])
    p8w, p = 101000.0 * np.exp(-z / 7800.0), 101000.0 * np.exp(-zm / 7800.0)
    t8w, t = np.maximum(300.0 - 6.5e-3 * z, 210.0), np.maximum(300.0 - 6.5e-3 * zm, 210.0)
    cloud = np.zeros(NZ)
    cloud[4:8] = 0.8

    def cols(profile):
        return cp.asarray(np.repeat(np.asarray(profile, np.float32)[:, None], NC, axis=1))
    return dict(p=cols(p), p8w=cols(p8w), t=cols(t), t8w=cols(t8w), dz=cols(np.diff(z)),
                pi=cols((p / 1.0e5) ** (287.0 / 1004.5)), qv=cols(0.014 * np.exp(-zm / 2500.0)),
                qc=cols(np.where(cloud > 0, 2e-4, 0.0)), qi=cols(np.zeros(NZ)), qs=cols(np.zeros(NZ)),
                cldfrac=cols(cloud), zeros=cols(np.zeros(NZ)))


def _sw(cp, engine, **extra):
    from woof.hex.mpasphys.rrtmg_sw_v842 import SCALAR_OUTPUTS, shortwave_slot
    s = _sounding(cp)
    configs = dict(config_radt_cld_overlap="maximum_random", config_radt_cld_dcorrlen="constant",
                   config_o3climatology=False)
    controls = engine.driver_controls(configs, xtime_s=0.0, dt_radtsw=1800.0, curr_julday=172.0,
                                      degrad=np.float32(np.pi / 180.0), dpd=np.float32(360.0 / 365.0))
    controls.update(gmt=np.float32(12.0), julday=172, icloud=1, has_reqc=0, has_reqi=0, has_reqs=0, **extra)
    sounding = dict(p3d=s["p"], t3d=s["t"], dz8w=s["dz"], pi3d=s["pi"], qv3d=s["qv"], qc3d=s["qc"],
                    qi3d=s["qi"], qs3d=s["qs"], cldfra3d=s["cldfrac"], re_cloud=s["zeros"], re_ice=s["zeros"],
                    re_snow=s["zeros"], p8w=s["p8w"], t8w=s["t8w"], controls=controls)
    surface = lambda v: cp.full(NC, v, dtype=cp.float32)  # noqa: E731
    diag = {n: surface(0) for n in SCALAR_OUTPUTS}
    diag.update(sfc_albedo=surface(0.18), o3clim=cp.full((3, NC), 1.0e-7, dtype=cp.float32))
    pools = dict(nCellsSolve=NC, rrtmg_sw_engine=engine, radiation_sw_input=sounding,
                 mesh=dict(latCell=cp.asarray(np.radians(LAT_DEG).astype(np.float32)),
                           lonCell=cp.asarray(np.radians(LON_DEG).astype(np.float32))),
                 sfc_input=dict(skintemp=surface(295), snow=surface(0), xice=surface(0), xland=surface(1)),
                 diag_physics=diag, tend_physics=dict(rthratensw=cp.zeros((NZ, NC), dtype=cp.float32)),
                 atm_input=dict(pin=cp.asarray(np.array([10.0, 500.0, 1000.0], np.float32))))
    call = SimpleNamespace(pools=pools, options=dict(config_microp_scheme="mp_thompson", config_microp_re=False),
                           itimestep=1, time_seconds=0.0, corrections=())
    shortwave_slot(call)
    return {f"{pool}/{name}": value.get() for pool in ("diag_physics", "tend_physics")
            for name, value in pools[pool].items()}


def _lw(cp, tables, gases):
    from woof.hex.mpasphys.rrtmg_lw_v842 import FLUX_FIELDS, radiation_lw_slot
    s = _sounding(cp)
    surface = lambda v: cp.full(NC, v, dtype=cp.float32)  # noqa: E731
    prepared = dict(pres_hyd=s["p"], pres2_hyd=s["p8w"], t=s["t"], t2=s["t8w"], dz=s["dz"], pi=s["pi"],
                    xlat=cp.asarray(LAT_DEG.astype(np.float32)))
    radshared = {name: cp.ascontiguousarray(s[key].T) for name, key in
                 (("qvrad", "qv"), ("qcrad", "qc"), ("qirad", "qi"), ("qsrad", "qs"))}
    diag = {("olrtoa" if n == "olr" else n): surface(0) for n in FLUX_FIELDS}
    diag.update(cldfrac=s["cldfrac"], re_cloud=s["zeros"], re_ice=s["zeros"], re_snow=s["zeros"],
                sfc_emiss=surface(0.98), o3clim=cp.full((3, NC), 1.0e-7, dtype=cp.float32),
                o3vmr=cp.zeros((NZ, NC), dtype=cp.float32),
                **{n: cp.zeros((NZ, NC), dtype=cp.float32) for n in ("rre_cloud", "rre_ice", "rre_snow")})
    pools = {"nCellsSolve": NC, "prepared": prepared, "radshared": radshared, "diag_physics": diag,
             "sfc_input": dict(skintemp=surface(295), xland=surface(1), xice=surface(0), snow=surface(0)),
             "atm_input": dict(pin=cp.asarray(np.array([10.0, 500.0, 1000.0], np.float32))),
             "tend_physics": dict(rthratenlw=cp.zeros((NZ, NC), dtype=cp.float32)),
             "rrtmg_lw_tables": tables, "retain_lw_profiles": False, "icloud": 1, "julday": 172,
             "radius_flags": (0, 0, 0), "wrf_gases": gases}
    options = dict(config_radt_cld_overlap="maximum_random", config_radt_cld_dcorrlen="constant",
                   config_o3climatology=False, config_microp_re=False, config_microp_scheme="mp_thompson",
                   config_radt_lw_scheme="rrtmg_lw", config_radt_sw_scheme="rrtmg_sw")
    radiation_lw_slot(SimpleNamespace(pools=pools, options=options, itimestep=1, time_seconds=0.0, corrections=()))
    return {f"{pool}/{name}": value.get() for pool in ("diag_physics", "tend_physics")
            for name, value in pools[pool].items()}


def _same(a, b):
    return all(np.array_equal(a[k].view(np.uint32), b[k].view(np.uint32)) for k in a)


MPAS_GASES = dict(co2=379.e-6, ch4=1774.e-9, n2o=319.e-9, cfc11=.251e-9, cfc12=.538e-9)


@pytest.fixture(scope="module")
def engines():
    cp = pytest.importorskip("cupy")
    from woof.core.rrtmg_sw import load_sw_tables
    from woof.hex.mpasphys.rrtmg_lw_v842 import initialize_device
    from woof.hex.mpasphys.rrtmg_sw_v842 import MPASShortwave
    from woof.ingest.rrtmg_coeffs import load_rrtmg_lw_coefficients
    loaded = load_rrtmg_lw_coefficients()
    raw = {module: {name: cp.asarray(np.ravel(np.asarray(value, np.float32), order="F"))
                    for name, value in arrays.items()}
           for module, arrays in loaded.items() if module.startswith("rrlw_kg")}
    return cp, MPASShortwave(tables=load_sw_tables()), initialize_device(raw)


@pytest.mark.gpu  # RRTMG kernels on the device
def test_shortwave_inputs_at_mpas_values_change_no_word(engines):
    cp, sw, _ = engines
    base = _sw(cp, sw)
    assert (base["diag_physics/coszr"] > 0).sum() >= 2
    assert _same(base, _sw(cp, sw, obscur=cp.zeros(NC, dtype=cp.float32)))
    assert _same(base, _sw(cp, sw, gases=MPAS_GASES))


@pytest.mark.gpu  # RRTMG kernels on the device
def test_shortwave_solar_input_is_solcon_times_one_minus_obscur(engines):
    cp, sw, _ = engines
    base = _sw(cp, sw)
    obscur = np.linspace(0.0, 0.9, NC).astype(np.float32)
    dimmed = _sw(cp, sw, obscur=cp.asarray(obscur))
    day = base["diag_physics/coszr"] > 0
    keep = 1.0 - obscur
    # The solver is linear in scon: every flux and heating rate of a sunlit column scales by 1 - obscur.
    for name in ("swdnt", "swupt", "swdnb", "swupb", "swdnbc", "swddir"):
        np.testing.assert_allclose(dimmed[f"diag_physics/{name}"][day], base[f"diag_physics/{name}"][day] * keep[day],
                                   rtol=2e-5, atol=1e-4, err_msg=name)
    # Heating is a flux difference over a layer, so its rounding is a cancellation's: looser.
    np.testing.assert_allclose(dimmed["tend_physics/rthratensw"][:, day],
                               base["tend_physics/rthratensw"][:, day] * keep[day], rtol=1e-3, atol=1e-9)
    # The top-of-atmosphere input is the solver's scon times the column's cosine.
    first = np.flatnonzero(day & (obscur > 0))[0]
    assert dimmed["diag_physics/swdnt"][first] < base["diag_physics/swdnt"][first]


@pytest.mark.gpu  # RRTMG kernels on the device
def test_camtr_gases_move_both_sides(engines):
    cp, sw, lw_tables = engines
    gases = wrfrad.camtr_gases(_session("2024-04-08_18:00:00", ghg=True))
    base_lw = _lw(cp, lw_tables, None)
    assert _same(base_lw, _lw(cp, lw_tables, MPAS_GASES))
    camtr_lw = _lw(cp, lw_tables, gases)
    assert not np.array_equal(base_lw["diag_physics/olrtoa"], camtr_lw["diag_physics/olrtoa"])
    base_sw, camtr_sw = _sw(cp, sw), _sw(cp, sw, gases=gases)
    day = base_sw["diag_physics/coszr"] > 0
    assert not np.array_equal(base_sw["diag_physics/swdnb"][day], camtr_sw["diag_physics/swdnb"][day])


@pytest.mark.gpu  # the eclipse geometry kernel
def test_binding_hands_the_slots_obscuration_and_gases(engines):
    """rrtmg_sw_v842.bind_native_pools on a stand-in provider at the 2024-04-08 eclipse: the obscuration is the WRF
    route's geometry at WRF's hour, the gases the clock's CAMtr ones, and nothing is added without the keys."""
    cp, sw, _ = engines
    from woof.eclipse_windows import EclipseGeometry
    from woof.hex.mpasphys.rrtmg_sw_v842 import bind_native_pools
    lat, lon = np.array([25.0, 30.0, 40.0, -40.0], np.float32), np.array([-105.0, -100.0, -85.0, 60.0], np.float32)
    n, nl = lat.size, 3
    degrad = np.float32(np.pi / 180.0)

    class Provider(dict):
        pass

    def provider(**config):
        p = Provider(prepared={k: cp.zeros((nl + 1, n), cp.float32) for k in (
                         "pres_hyd_p", "t_p", "dz_p", "pi_p", "qvrad_p", "qcrad_p", "qirad_p", "qsrad_p",
                         "pres2_hyd_p", "t2_p")},
                     diag_physics=dict(cldfrac=cp.zeros((nl, n), cp.float32)),
                     scalar_state=dict(dt_radtsw=np.float32(1800.0), has_reqc=0, has_reqi=0, has_reqs=0),
                     constants=dict(degrad=degrad, dpd=np.float32(360.0 / 365.0)),
                     mesh=dict(latCell=cp.asarray(lat * degrad), lonCell=cp.asarray(lon * degrad)))
        session = _session("2024-04-08_18:00:00", **config) if config else SimpleNamespace(
            arguments=SimpleNamespace(calendar={"current_date": "2024-04-08_18:00:00"}), config=SimpleNamespace())
        session.layout = SimpleNamespace(dimensions=dict(nVertLevels=nl, nCellsSolve=n))
        tables = {"curr_julday": np.array(98.75, np.float32), "gmt": np.array(18.0, np.float32),
                  "julday": np.array(99, np.int32), "year": np.array(2024, np.int32)}
        p.session, p.values, p.rrtmg_sw_v842_resources = session, {}, sw
        p.native = SimpleNamespace(get_table=lambda name: (tables[name.rsplit(".", 1)[1]],))
        return p

    call = SimpleNamespace(time_seconds=0.0, options=dict(
        config_microp_re=False, config_microp_scheme="mp_thompson", config_radt_cld_overlap="maximum_random",
        config_radt_cld_dcorrlen="constant", config_o3climatology=False))
    plain = bind_native_pools(provider(), call).values["radiation_sw_input"]["controls"]
    assert "obscur" not in plain and "gases" not in plain
    on = bind_native_pools(provider(eclipse=True, ghg=True), call).values["radiation_sw_input"]["controls"]
    hour = wrfrad.wrf_eclipse_hour(on["gmt"], on["xtime"], on["radt"])
    expected = EclipseGeometry((lat * degrad) / degrad, (lon * degrad) / degrad).at(
        datetime(2024, 4, 8, 18), native_hour=hour)
    np.testing.assert_array_equal(on["obscur"].get().view(np.uint32), expected.get().view(np.uint32))
    obscur = on["obscur"].get()
    assert obscur[0] > 0.5 and obscur[3] == 0.0
    assert on["gases"] == wrfrad.camtr_gases(_session("2024-04-08_18:00:00", ghg=True))
