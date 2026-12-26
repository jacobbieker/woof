"""woof.nn ``mode = "substitute"``: a column model stands in for the radiation call.

The stand-in sits at the scheme's call site (woof.core.emulator_seam), so
on a substituted call the scheme does not run; it runs only when a column
falls back.  The WRF route (one LW+SW call returning a RadiationResult) and
the hex MPAS suite (the rrtmg_sw / rrtmg_lw slot engine calls) hand the
model the same columns.  Exact mode refuses it; the receipt and the
restart identity name both artefacts.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from woof.core import emulator_seam
from woof.nn import launch, substitute
from woof.nn.manifest import FieldSpec, write_mlp_artefact

NZ, NY, NX = 4, 3, 5
N = NY * NX
SW_IN = ("p", "t", "qv", "qc", "cldfra", "albedo", "coszen")
LW_IN = ("p", "t", "qv", "qc", "cldfra", "tsk", "emiss")
SW_OUT = ("rthratensw", "swdnb", "swupb", "swupt")
LW_OUT = ("rthratenlw", "lwdnb", "lwupb", "lwupt")


def _artefact(path, ins, outs, *, levels=NZ, out_mean=1.0, in_min=-1e30, in_max=1e30, name=None,
              units=None):
    kinds = dict(substitute.VOCABULARY, **substitute.SW_OUTPUTS, **substitute.LW_OUTPUTS)
    units = units or {}
    spec = lambda n: FieldSpec(n, units.get(n, kinds[n][0]), levels if kinds[n][1] == "3d" else 1)
    i, o = tuple(spec(n) for n in ins), tuple(spec(n) for n in outs)
    n_in, n_out = sum(f.levels for f in i), sum(f.levels for f in o)
    layers = [(np.zeros((4, n_in)), np.zeros(4)), (np.zeros((n_out, 4)), np.zeros(n_out))]
    write_mlp_artefact(path, name=name or path.name, inputs=i, outputs=o, layers=layers, activation="tanh",
                       input_mean=np.zeros(n_in), input_std=np.ones(n_in),
                       output_mean=np.full(n_out, out_mean), output_std=np.ones(n_out),
                       input_min=np.full(n_in, in_min), input_max=np.full(n_in, in_max),
                       training={"intended_mode": "substitute"})
    return path


def _pair(tmp_path, **over):
    sw = _artefact(tmp_path / "sw", SW_IN, SW_OUT, **over)
    lw = _artefact(tmp_path / "lw", LW_IN, LW_OUT, **over)
    return sw, lw


def _settings(sw=None, lw=None, **over):
    base = dict(source=None, mode="substitute", scheme="radiation", inputs=None, outputs=None, levels=None,
                tap=None, tap_every=1, tap_columns=10, tap_seed=0, backend="numpy", limit_outputs=False,
                positivity=False, model_sw=sw, model_lw=lw)
    base.update(over)
    return launch.NNSettings(**base)


@pytest.fixture(autouse=True)
def _clean_seam(monkeypatch):
    monkeypatch.delenv("GPUWM_WRF_EXACT", raising=False)
    yield
    for seat in emulator_seam.installed():
        emulator_seam.remove(seat)


# ------------------------------------------------------------------ settings

def _toml(tmp_path, body):
    path = tmp_path / "nn.toml"
    path.write_text("[nn]\n" + body)
    return path


def test_substitute_reads_model_sw_and_model_lw(tmp_path):
    s = launch.read_settings(_toml(tmp_path, 'mode = "substitute"\nscheme = "radiation"\n'
                                              'model_sw = "sw"\nmodel_lw = "lw"\nbackend = "numpy"\n'))
    assert s.mode == "substitute" and s.applies
    assert s.model_sw == (tmp_path / "sw").resolve() and s.model_lw == (tmp_path / "lw").resolve()
    assert s.model is None
    assert s.identity()["model_sw"] == "sw"


@pytest.mark.parametrize("body, message", [
    ('mode = "substitute"\nscheme = "pbl"\nmodel_sw = "sw"\n', "stands in for"),
    ('mode = "substitute"\nscheme = "radiation"\n', "needs model_sw and/or model_lw"),
    ('mode = "substitute"\nscheme = "radiation"\nmodel = "m"\nmodel_sw = "sw"\n', "not model"),
    ('mode = "replace"\nscheme = "radiation"\nmodel = "m"\nmodel_sw = "sw"\n', "belong to"),
])
def test_substitute_settings_refusals(tmp_path, body, message):
    with pytest.raises(launch.NNConfigError, match=message):
        launch.read_settings(_toml(tmp_path, body))


def test_exact_mode_refuses_substitute(tmp_path, monkeypatch):
    monkeypatch.setenv("GPUWM_WRF_EXACT", "1")
    with pytest.raises(launch.NNConfigError, match="not WRF-identical"):
        launch.read_settings(_toml(tmp_path, 'mode = "substitute"\nscheme = "radiation"\nmodel_sw = "sw"\n'))


def test_registry_row_for_substitute():
    rows = launch.registry_rows()
    row = rows["substitute"]
    assert row["wrf_identical"] is False and row["schemes"] == ["radiation"]
    assert set(row["seats"]) == {"wrf", "hex"} and row["hex"]["schemes"] == ["radiation"]
    assert "does not run" in row["behavior"]
    assert rows["residual"]["hex"]["schemes"] == ["total"]


# ------------------------------------------------------------------ artefacts

def test_artefact_vocabulary_is_checked(tmp_path):
    settings = _settings()
    bad = _artefact(tmp_path / "bad", SW_IN, SW_OUT, units={"swdnb": "K s-1"})
    with pytest.raises(launch.NNConfigError, match="vocabulary"):
        substitute.ColumnEmulator(bad, "sw", settings)
    short = _artefact(tmp_path / "short", SW_IN, ("rthratensw", "swdnb"))
    with pytest.raises(launch.NNConfigError, match="must output"):
        substitute.ColumnEmulator(short, "sw", settings)
    dark = _artefact(tmp_path / "dark", ("p", "t"), SW_OUT)
    with pytest.raises(launch.NNConfigError, match="takes coszen"):
        substitute.ColumnEmulator(dark, "sw", settings)
    lw = substitute.ColumnEmulator(_artefact(tmp_path / "lw", LW_IN, LW_OUT), "lw", settings)
    with pytest.raises(launch.NNConfigError, match="spans 4 layers"):
        lw.check_levels(NZ + 1, "this domain")


def _columns(coszen=None):
    rng = np.random.default_rng(3)
    cols = {n: rng.random((NZ, N), dtype=np.float32) for n in ("p", "t", "dz", "qv", "qc", "qi", "qs", "cldfra")}
    for n in ("tsk", "albedo", "emiss", "xland"):
        cols[n] = rng.random(N, dtype=np.float32)
    cols["coszen"] = np.linspace(-0.5, 1.0, N, dtype=np.float32) if coszen is None else coszen
    return cols


def test_shortwave_is_dark_at_night_and_fallback_merges_the_scheme(tmp_path):
    settings = _settings()
    sw = substitute.ColumnEmulator(_artefact(tmp_path / "sw", SW_IN, SW_OUT, in_max=1.5), "sw", settings)
    cols = _columns()
    cols["p"][:, 7] = 5.0   # out of the trained range: column 7 falls back
    called = []

    def real():
        called.append(1)
        return {"rthratensw": np.full((NZ, N), 9.0, np.float32), "swdnb": np.full(N, 9.0, np.float32)}

    out = sw(cols, real)
    assert called == [1] and sw.scheme_calls == 1 and sw.calls == 1
    night = cols["coszen"] <= 0
    assert out["swdnb"].shape == (N,) and out["rthratensw"].shape == (NZ, N)
    assert np.all(out["swdnb"][night & (np.arange(N) != 7)] == 0)
    assert out["swdnb"][7] == 9.0 and np.all(out["rthratensw"][:, 7] == 9.0)
    day = (~night) & (np.arange(N) != 7)
    assert np.all(out["swdnb"][day] == 1.0) and np.all(out["swupb"][day] == 1.0)
    # In range: the scheme is not called at all.
    cols["p"][:, 7] = 0.5
    out = sw(cols, lambda: pytest.fail("the scheme ran on an in-range call"))
    assert sw.scheme_calls == 1 and sw.calls == 2


# ------------------------------------------------------------------ WRF route

def _wrf(tmp_path, monkeypatch):
    sw, lw = _pair(tmp_path)
    seat = substitute.RadiationSubstitute(_settings(sw, lw), "wrf")
    cos = np.linspace(-0.2, 0.9, N, dtype=np.float32)
    monkeypatch.setattr(seat, "_wrf_coszen", lambda geometry, state, cfg: cos)
    state = SimpleNamespace(p=np.zeros((NZ, NY, NX), np.float32), elapsed_seconds=0.0)
    rng = np.random.default_rng(1)
    atmosphere = {k: rng.random((NZ, NY, NX), dtype=np.float32) * 0.5
                  for k in ("pressure", "temperature", "dz", "qv", "qc")}
    atmosphere.update(qi=None, qs=None)
    fields = {k: rng.random((NY, NX), dtype=np.float32) * 0.5 for k in ("tsk", "albedo", "emiss", "xland")}
    fields["radiation_cldfra3"] = rng.random((NZ, NY, NX), dtype=np.float32) * 0.5
    seat._wrf_cloud = "view"   # what attach_wrf picks for icloud = 3
    return seat, state, atmosphere, fields, cos


def test_wrf_stand_in_returns_a_radiation_result_without_the_scheme(tmp_path, monkeypatch):
    from woof.core.physics import RadiationResult

    seat, state, atmosphere, fields, cos = _wrf(tmp_path, monkeypatch)
    result = seat.wrf_radiation(real=lambda: pytest.fail("the scheme ran"), atmosphere=atmosphere,
                                fields=fields, state=state, cfg=SimpleNamespace(), geometry=SimpleNamespace())
    assert isinstance(result, RadiationResult)
    assert result.rthratensw.shape == (NZ, NY, NX) and result.rthratenlw.shape == (NZ, NY, NX)
    day = (cos > 0).reshape(NY, NX)
    np.testing.assert_array_equal(result.swdown, np.where(day, 1.0, 0.0))
    np.testing.assert_array_equal(result.gsw, np.zeros((NY, NX)))   # swdnb - swupb
    np.testing.assert_array_equal(result.glw, np.ones((NY, NX)))
    np.testing.assert_array_equal(result.olr, np.ones((NY, NX)))
    np.testing.assert_array_equal(result.coszen, cos.reshape(NY, NX))
    assert result.swddir is None and result.swddif is None
    np.testing.assert_array_equal(result.cldfra, fields["radiation_cldfra3"])   # the fraction the model was fed


def test_wrf_boundary_fluxes_come_from_the_artefacts(tmp_path, monkeypatch):
    seat, state, atmosphere, fields, cos = _wrf(tmp_path, monkeypatch)
    seat._wrf_boundary = ("swupt", "lwupb", "lwdnbc")
    result = seat.wrf_radiation(real=lambda: pytest.fail("the scheme ran"), atmosphere=atmosphere,
                                fields=fields, state=state, cfg=SimpleNamespace(), geometry=SimpleNamespace())
    flux = result.boundary_fluxes
    assert set(flux) == {"swupt", "lwupb", "lwdnbc"}
    np.testing.assert_array_equal(flux["lwupb"], np.ones((NY, NX)))
    np.testing.assert_array_equal(flux["swupt"], np.where((cos > 0).reshape(NY, NX), 1.0, 0.0))
    np.testing.assert_array_equal(flux["lwdnbc"], np.zeros((NY, NX)))   # not emulated: zero


def test_wrf_cloud_fraction_source_follows_icloud():
    source = substitute.RadiationSubstitute._wrf_cloud_source
    assert source(SimpleNamespace(icloud=3, cu_rad_feedback=False)) == "view"
    assert source(SimpleNamespace(icloud=1, cu_rad_feedback=True)) == "view"
    assert source(SimpleNamespace(icloud=1, cu_rad_feedback=False)) == "cal_cldfra1"
    assert source(SimpleNamespace(icloud=0, cu_rad_feedback=False)) == "clear"
    with pytest.raises(launch.NNConfigError, match="icloud = 2"):
        source(SimpleNamespace(icloud=2, cu_rad_feedback=False))


def test_a_fallback_drops_the_schemes_total_heating(tmp_path, monkeypatch):
    from woof.core.physics import RadiationResult

    seat, state, atmosphere, fields, cos = _wrf(tmp_path, monkeypatch)
    sw, lw = _pair(tmp_path / "narrow", in_max=1e-3)   # every column out of range: the scheme runs once
    narrow = substitute.RadiationSubstitute(_settings(sw, lw), "wrf")
    narrow._wrf_cloud, narrow._wrf_coszen = seat._wrf_cloud, seat._wrf_coszen
    seat = narrow
    z = np.zeros((NZ, NY, NX), np.float32)
    s2 = np.full((NY, NX), 7.0, np.float32)
    calls = []

    def real():
        calls.append(1)
        return RadiationResult(rthratenlw=z, rthratensw=z, swdown=s2, glw=s2, gsw=s2 * 0.5, olr=s2,
                               rthraten_total=z + 1.0)
    result = seat.wrf_radiation(real=real, atmosphere=atmosphere, fields=fields, state=state,
                                cfg=SimpleNamespace(), geometry=SimpleNamespace())
    assert len(calls) == 1 and result.rthraten_total is None
    # Day columns take the scheme's values; a night column's shortwave is dark without the scheme.
    day = (cos > 0).reshape(NY, NX)
    np.testing.assert_array_equal(result.swdown, np.where(day, s2, 0.0))


def test_wrf_seat_receipt_and_identity(tmp_path, monkeypatch):
    seat, *_ = _wrf(tmp_path, monkeypatch)
    seat.install("wrf.radiation", seat.wrf_radiation)
    assert emulator_seam.get("wrf.radiation") == seat.wrf_radiation
    identity = seat.identity()
    assert identity["mode"] == "substitute" and identity["model"]["name"] == "sw:sw+lw:lw"
    assert identity["model_sw"]["weights_sha256"] and identity["model_lw"]["manifest_sha256"]
    assert identity == substitute.identity(seat.settings)   # what a restart recomputes from the launch
    assert seat.after_nonmicrophysics(None, None, "held") == "held"
    receipt = seat.close()
    assert receipt["seats"] == ["wrf.radiation"] and receipt["wrf_identical"] is False
    assert receipt["sw"]["model"] == "sw" and receipt["lw"]["scheme_calls"] == 0
    assert emulator_seam.get("wrf.radiation") is None


def test_wrf_needs_both_artefacts(tmp_path):
    sw, _ = _pair(tmp_path)
    seat = substitute.RadiationSubstitute(_settings(sw, None), "wrf")
    with pytest.raises(launch.NNConfigError, match="needs both"):
        seat.attach_wrf(SimpleNamespace(p=np.zeros((NZ, NY, NX))), SimpleNamespace())


def test_wrf_attach_refuses_products_the_stand_in_does_not_make(tmp_path, monkeypatch):
    import woof.config
    import woof.core.physics_inventory as inventory
    import woof.core.sparse_radiation as sparse

    monkeypatch.setattr(woof.config, "radiation_enabled", lambda cfg: True)
    monkeypatch.setattr(inventory, "radiation_spectral_fields", lambda cfg: ())
    monkeypatch.setattr(inventory, "radiation_boundary_flux_names", lambda cfg: ())
    monkeypatch.setattr(sparse, "sparse_radiation_enabled", lambda: False)
    sw, lw = _pair(tmp_path)
    class Driver:   # the seat's owner is held by weak reference
        pass

    driver = Driver()
    state = SimpleNamespace(p=np.zeros((NZ, NY, NX), np.float32), physics=driver)
    cfg = SimpleNamespace(ra_sw_physics=4, ra_lw_physics=4, swint_opt=1, icloud=3)
    with pytest.raises(launch.NNConfigError, match="swint_opt = 1"):
        substitute.RadiationSubstitute(_settings(sw, lw), "wrf").attach_wrf(state, cfg)
    assert emulator_seam.installed() == ()
    cfg.swint_opt = 0
    seat = substitute.RadiationSubstitute(_settings(sw, lw), "wrf")
    seat.attach_wrf(state, cfg)
    assert emulator_seam.installed() == ("wrf.radiation",)
    seat.close()


def test_wrf_ozone_input_is_the_cam_climatology_at_the_call(tmp_path, monkeypatch):
    from datetime import datetime

    from woof.core.cam_ozone import ROUTING_ROOT_CLIMATOLOGY, CamOzoneState

    import woof.config
    import woof.core.physics_inventory as inventory
    import woof.core.sparse_radiation as sparse

    monkeypatch.setattr(woof.config, "radiation_enabled", lambda cfg: True)
    monkeypatch.setattr(inventory, "radiation_spectral_fields", lambda cfg: ())
    monkeypatch.setattr(inventory, "radiation_boundary_flux_names", lambda cfg: ())
    monkeypatch.setattr(sparse, "sparse_radiation_enabled", lambda: False)
    sw = _artefact(tmp_path / "sw", (*SW_IN, "o3"), SW_OUT)
    lw = _artefact(tmp_path / "lw", (*LW_IN, "o3"), LW_OUT)

    class Driver:
        pass

    state = SimpleNamespace(p=np.zeros((NZ, NY, NX), np.float32), physics=Driver(), elapsed_seconds=5400.0)
    cfg = SimpleNamespace(ra_sw_physics=4, ra_lw_physics=4, swint_opt=0, icloud=3, o3input=0)
    with pytest.raises(launch.NNConfigError, match="o3input = 0"):
        substitute.RadiationSubstitute(_settings(sw, lw), "wrf").attach_wrf(state, cfg)
    cfg.o3input = 2
    seat = substitute.RadiationSubstitute(_settings(sw, lw), "wrf")
    seat.attach_wrf(state, cfg)
    lat = np.linspace(-60, 70, N, dtype=np.float32).reshape(NY, NX)
    lon = np.linspace(-170, 170, N, dtype=np.float32).reshape(NY, NX)
    geometry = SimpleNamespace(start_time=datetime(2026, 3, 1), latitude_deg=lat, longitude_deg=lon)
    pressure = np.broadcast_to(np.array([90000, 50000, 10000, 3000], np.float32)[:, None, None],
                               (NZ, NY, NX)).copy()
    o3 = seat._wrf_o3({"pressure": pressure}, state, geometry, np)
    want = CamOzoneState(geometry.start_time, lat, lon, ROUTING_ROOT_CLIMATOLOGY).evaluate(pressure, 5400.0)
    np.testing.assert_array_equal(o3, want.reshape(NZ, N))
    assert o3.shape == (NZ, N) and (o3 > 0).all() and (o3[3] > o3[0]).all()
    # Later calls reuse the held buffer; layers above the climatology's top, below its bottom and on random
    # pressures in between take ozn_p_int's three branches.
    rng = np.random.default_rng(3)
    deep = np.concatenate([np.full((1, NY, NX), 108000, np.float32),
                           rng.uniform(20, 101000, (4, NY, NX)).astype(np.float32),
                           np.full((1, NY, NX), 1.0, np.float32)])
    from woof.ingest.wrf_ozone import load_ozone_climatology
    plev = load_ozone_climatology().plev
    deep[1], deep[4] = plev[-1], plev[0]                       # exactly on the bottom and top climatology levels
    later = SimpleNamespace(p=deep, elapsed_seconds=40 * 86400.0 + 3600.0)
    got = seat._wrf_o3({"pressure": deep}, later, geometry, np)
    want = CamOzoneState(geometry.start_time, lat, lon, ROUTING_ROOT_CLIMATOLOGY).evaluate(deep, 40 * 86400.0 + 3600.0)
    np.testing.assert_allclose(got, want.reshape(6, N), rtol=2e-6, atol=0)
    seat.close()
    hex_seat = substitute.RadiationSubstitute(_settings(sw, lw), "hex")
    with pytest.raises(launch.NNConfigError, match="WRF route only"):
        hex_seat.attach_hex(SimpleNamespace(), mode="correct", n_levels=NZ)


# ------------------------------------------------------------------ hex route

def test_hex_stand_ins_fill_every_slot_output(tmp_path):
    from woof.hex.mpasphys.rrtmg_lw_v842 import FLUX_FIELDS
    from woof.hex.mpasphys.rrtmg_sw_v842 import SCALAR_OUTPUTS

    sw, lw = _pair(tmp_path)
    seat = substitute.RadiationSubstitute(_settings(sw, lw), "hex")
    cols = _columns()
    fields = {"p3d": cols["p"], "t3d": cols["t"], "dz8w": cols["dz"], "qv3d": cols["qv"], "qc3d": cols["qc"],
              "qi3d": cols["qi"], "qs3d": cols["qs"], "cldfra3d": cols["cldfra"]}
    surface = {"tsk": cols["tsk"], "albedo": cols["albedo"], "xland": cols["xland"]}
    lat = np.full(N, 0.3, np.float32)
    lon = np.linspace(0, 2 * np.pi, N, endpoint=False).astype(np.float32)
    options = {"degrad": np.float32(np.pi / 180), "xtime": 600.0, "radt": 30.0, "gmt": 12.0, "declin": 0.1}
    out = seat.hex_sw(fields=fields, surface=surface, lat_cell=lat, lon_cell=lon, options=options,
                      real=lambda: pytest.fail("the scheme ran"))
    assert set(SCALAR_OUTPUTS) <= set(out) and out["rthratensw"].shape == (NZ, N)
    day = out["coszr"] > 0
    assert day.any() and (~day).any()
    np.testing.assert_array_equal(out["swdnb"], np.where(day, 1.0, 0.0))
    np.testing.assert_array_equal(out["swdnbc"], np.zeros(N))   # not emulated: zero
    with pytest.raises(launch.NNConfigError, match="aerosol-aware"):
        seat.hex_sw(fields=fields, surface=surface, lat_cell=lat, lon_cell=lon, options=options,
                    real=lambda: pytest.fail("the scheme ran"), aerosols={"nwfa": cols["qc"]})
    state = dict(fields, tsk=cols["tsk"], emiss=cols["emiss"], xland=cols["xland"],
                 re_cloud=cols["qc"], re_ice=cols["qi"], re_snow=cols["qs"])
    out = seat.hex_lw(state=state, real=lambda: pytest.fail("the scheme ran"))
    assert set(FLUX_FIELDS) <= set(out) and out["rthratenlw"].shape == (NZ, N)
    np.testing.assert_array_equal(out["glw"], np.ones(N))
    np.testing.assert_array_equal(out["olr"], np.ones(N))
    assert out["rre_cloud"] is cols["qc"]


def test_hex_attach_refuses_exact_mode_and_other_slots(tmp_path):
    from woof.hex.mpasphys.driver_v842 import Backend
    from woof.hex.mpasphys.rrtmg_lw_v842 import radiation_lw_slot
    from woof.hex.mpasphys.rrtmg_sw_v842 import shortwave_slot

    sw, lw = _pair(tmp_path)
    seat = substitute.RadiationSubstitute(_settings(sw, lw), "hex")
    with pytest.raises(launch.NNConfigError, match="physics-mode exact"):
        seat.attach_hex(SimpleNamespace(), mode="exact", n_levels=NZ)
    other = SimpleNamespace(driver=SimpleNamespace(registry=SimpleNamespace(_callbacks={
        ("radiation_sw", "rrtmg_sw", Backend.HEX_CUDA): lambda call: None})))
    with pytest.raises(NotImplementedError, match="RRFS"):
        seat.attach_hex(other, mode="correct", n_levels=NZ)
    native = SimpleNamespace(driver=SimpleNamespace(registry=SimpleNamespace(_callbacks={
        ("radiation_sw", "rrtmg_sw", Backend.HEX_CUDA): shortwave_slot,
        ("radiation_lw", "rrtmg_lw", Backend.HEX_CUDA): radiation_lw_slot})))
    # A refusal on the second slot leaves the seam empty (nothing installed before every check passed).
    half = SimpleNamespace(driver=SimpleNamespace(registry=SimpleNamespace(_callbacks={
        ("radiation_sw", "rrtmg_sw", Backend.HEX_CUDA): shortwave_slot})))
    with pytest.raises(NotImplementedError):
        substitute.RadiationSubstitute(_settings(sw, lw), "hex").attach_hex(half, mode="correct", n_levels=NZ)
    assert emulator_seam.installed() == ()
    spectral = SimpleNamespace(driver=SimpleNamespace(registry=native.driver.registry,
                                                      config=SimpleNamespace(spectral_output="bands")))
    with pytest.raises(launch.NNConfigError, match="spectral"):
        substitute.RadiationSubstitute(_settings(sw, lw), "hex").attach_hex(spectral, mode="correct",
                                                                             n_levels=NZ)
    # The driver's own physics mode, and the aerosol-aware shortwave call, refuse too.
    for config, message in ((SimpleNamespace(mode="exact"), "physics mode is exact"),
                            (SimpleNamespace(aerosol_radiation=object()), "aer_opt = 1 or 2"),
                            (SimpleNamespace(options={"config_microp_scheme": "mp_thompson_aerosols"}),
                             "aerosol-aware")):
        refused = SimpleNamespace(driver=SimpleNamespace(registry=native.driver.registry, config=config))
        with pytest.raises(launch.NNConfigError, match=message):
            substitute.RadiationSubstitute(_settings(sw, lw), "hex").attach_hex(refused, mode="correct",
                                                                                 n_levels=NZ)
    assert emulator_seam.installed() == ()
    # The CUDA pools route's wrapper (its callback held as the first default) is the native slot too.
    def invoke(call, callback=shortwave_slot, descriptor=None, slot="radiation_sw"):
        return callback(call)
    wrapped = SimpleNamespace(driver=SimpleNamespace(registry=SimpleNamespace(_callbacks={
        ("radiation_sw", "rrtmg_sw", Backend.HEX_CUDA): invoke})))
    substitute.RadiationSubstitute(_settings(sw, None), "hex").attach_hex(wrapped, mode="correct", n_levels=NZ)
    assert emulator_seam.installed() == ("hex.radiation_sw",)
    emulator_seam.remove("hex.radiation_sw")
    seat = substitute.RadiationSubstitute(_settings(sw, lw), "hex")
    seat.attach_hex(native, mode="correct", n_levels=NZ)
    assert emulator_seam.installed() == ("hex.radiation_lw", "hex.radiation_sw")
    assert "swdnbc" in seat.not_emulated and "gsw" not in seat.not_emulated
    receipt = seat.close()
    assert receipt["route"] == "hex" and receipt["mpas_identical"] is False
    assert emulator_seam.installed() == ()


def test_a_stand_in_serves_only_its_own_live_run():
    class Run:
        pass
    run, other = Run(), Run()
    stand_in = lambda **_: "stood in"
    emulator_seam.install("wrf.radiation", stand_in, owner=run)
    assert emulator_seam.get("wrf.radiation", owner=run) is stand_in
    assert emulator_seam.get("wrf.radiation", owner=other) is None
    # A run that dies without closing its seat leaks nothing into the next one.
    del run
    import gc
    gc.collect()
    assert emulator_seam.get("wrf.radiation") is None and emulator_seam.installed() == ()
    emulator_seam.install("wrf.radiation", lambda **_: None, owner=other)


def test_seam_is_empty_by_default_and_refuses_unknown_seats():
    assert emulator_seam.installed() == ()
    assert emulator_seam.get("wrf.radiation") is None
    with pytest.raises(ValueError, match="unknown substitution seat"):
        emulator_seam.install("wrf.pbl", lambda **_: None)


# ------------------------------------------------------------------ call tap (training data at the seats)

def test_call_tap_settings(tmp_path):
    path = _toml(tmp_path, 'mode = "tap"\nscheme = "radiation"\ntap_target = "call"\ntap = "rad"\n')
    settings = launch.read_settings(path)
    assert settings.tap_target == "call" and settings.tap == (tmp_path / "rad").resolve()
    for body, message in (('mode = "tap"\nscheme = "pbl"\ntap_target = "call"\ntap = "rad"\n', "radiation"),
                          ('mode = "tap"\nscheme = "radiation"\ntap_target = "call"\ntap = "rad"\nlevels = 3\n',
                           "no inputs")):
        with pytest.raises(launch.NNConfigError, match=message):
            launch.read_settings(_toml(tmp_path, body))


def _tap_settings(tmp_path, **over):
    return _settings(mode="tap", tap=tmp_path / "rad", tap_target="call", tap_columns=6, **over)


def test_wrf_call_tap_records_the_scheme_and_changes_nothing(tmp_path, monkeypatch):
    from woof.core.physics import RadiationResult
    from woof.nn.tap import read_tap

    seat = substitute.RadiationCallTap(_tap_settings(tmp_path), "wrf")
    cos = np.linspace(-0.2, 0.9, N, dtype=np.float32)
    monkeypatch.setattr(seat, "_wrf_coszen", lambda geometry, state, cfg: cos)
    monkeypatch.setattr(seat, "_wrf_solcon", lambda geometry, state, cfg: np.float32(1361.0))
    rng = np.random.default_rng(2)
    state = SimpleNamespace(p=np.zeros((NZ, NY, NX), np.float32), elapsed_seconds=720.0,
                            effc=rng.random((NZ, NY, NX), dtype=np.float32))
    atmosphere = {k: rng.random((NZ, NY, NX), dtype=np.float32) for k in ("pressure", "temperature", "dz", "qv")}
    atmosphere.update(qc=None, qi=None, qs=None)
    fields = {k: rng.random((NY, NX), dtype=np.float32) for k in ("tsk", "albedo", "emiss", "xland")}
    seat._wrf_cloud = "clear"
    def two():
        return rng.random((NY, NX), dtype=np.float32)
    result = RadiationResult(rthratenlw=rng.random((NZ, NY, NX), dtype=np.float32),
                             rthratensw=rng.random((NZ, NY, NX), dtype=np.float32), swdown=two(), glw=two(),
                             gsw=two(), olr=two())
    out = seat.wrf_record(real=lambda: result, atmosphere=atmosphere, fields=fields, state=state,
                          cfg=SimpleNamespace(), geometry=SimpleNamespace())
    assert out is result   # the scheme's own result, untouched
    receipt = seat.close()
    assert receipt["wrf_identical"] is True and seat.identity() is None
    sw = read_tap(tmp_path / "rad" / "sw")
    assert sw["attrs"]["target"] == "call" and sw["attrs"]["side"] == "sw"
    names = [f.name for f in sw["inputs_spec"]]
    assert names == list(substitute.SW_TAP_INPUTS)
    idx = sw["column_index"][0]
    x = sw["inputs"][0]
    sl = {f.name: s for f, s in zip(sw["inputs_spec"], np.cumsum([0] + [f.levels for f in sw["inputs_spec"]]))}
    np.testing.assert_array_equal(x[sl["t"]:sl["t"] + NZ], atmosphere["temperature"].reshape(NZ, N)[:, idx])
    np.testing.assert_array_equal(x[sl["re_cloud"]:sl["re_cloud"] + NZ], state.effc.reshape(NZ, N)[:, idx])
    np.testing.assert_array_equal(x[sl["solcon"]], np.full(6, 1361.0, np.float32))
    outs = [f.name for f in sw["outputs_spec"]]
    assert outs[:3] == ["rthratensw", "swdnb", "swupb"]
    np.testing.assert_allclose(sw["targets"][0][NZ + 1], (result.swdown - result.gsw).reshape(N)[idx])
    lw = read_tap(tmp_path / "rad" / "lw")
    assert [f.name for f in lw["outputs_spec"]] == ["rthratenlw", "lwdnb", "lwupt"]
    assert lw["time_seconds"][0] == 720.0


def test_hex_call_tap_records_and_returns_the_scheme_outputs(tmp_path):
    from woof.nn.tap import read_tap

    seat = substitute.RadiationCallTap(_tap_settings(tmp_path), "hex")
    cols = _columns()
    fields = {"p3d": cols["p"], "t3d": cols["t"], "dz8w": cols["dz"], "qv3d": cols["qv"], "qc3d": cols["qc"],
              "qi3d": cols["qi"], "qs3d": cols["qs"], "cldfra3d": cols["cldfra"], "re_cloud": cols["qc"] * 1e-5}
    surface = {"tsk": cols["tsk"], "albedo": cols["albedo"], "xland": cols["xland"]}
    options = {"degrad": np.float32(np.pi / 180), "xtime": 600.0, "radt": 30.0, "gmt": 12.0, "declin": 0.1,
               "solcon": 1350.0}
    scheme = {"rthratensw": np.ones((NZ, N), np.float32), "swdnb": np.full(N, 5.0, np.float32),
              "swupb": np.ones(N, np.float32), "coszr": np.zeros(N, np.float32)}
    out = seat.hex_sw(fields=fields, surface=surface, lat_cell=np.full(N, 0.3, np.float32),
                      lon_cell=np.zeros(N, np.float32), options=options, real=lambda: scheme,
                      aerosols={"nwfa": cols["qc"]}, time_seconds=1800.0)
    assert out is scheme
    state = dict(fields, tsk=cols["tsk"], emiss=cols["emiss"], xland=cols["xland"], re_ice=cols["qi"],
                 re_snow=cols["qs"])
    lw_out = {"rthratenlw": np.ones((NZ, N), np.float32), "lwdnb": np.ones(N, np.float32),
              "glw": np.ones(N, np.float32)}
    assert seat.hex_lw(state=state, real=lambda: lw_out, time_seconds=1800.0) is lw_out
    seat.close()
    sw = read_tap(tmp_path / "rad" / "sw")
    assert sw["time_seconds"][0] == 1800.0 and sw["inputs"].shape[2] == 6
    spec = {f.name: s for f, s in zip(sw["inputs_spec"], np.cumsum([0] + [f.levels for f in sw["inputs_spec"]]))}
    idx = sw["column_index"][0]
    np.testing.assert_allclose(sw["inputs"][0][spec["re_cloud"]:spec["re_cloud"] + NZ],
                               (cols["qc"] * 1e-5 * 1e6)[:, idx], rtol=1e-6)   # metres -> microns
    np.testing.assert_array_equal(sw["inputs"][0][spec["re_ice"]:spec["re_ice"] + NZ], 0.0)   # absent: zero
    lw = read_tap(tmp_path / "rad" / "lw")
    assert [f.name for f in lw["outputs_spec"]] == ["rthratenlw", "lwdnb"]


def test_incident_scaled_shortwave(tmp_path):
    ins = SW_IN
    path = _artefact(tmp_path / "sw", ins, SW_OUT)
    import json
    manifest = json.loads((path / "manifest.json").read_text())
    manifest["training"]["sw_scale"] = "incident"
    (path / "manifest.json").write_text(json.dumps(manifest))
    sw = substitute.ColumnEmulator(path, "sw", _settings())
    cols = _columns()
    cols["solcon"] = np.full(N, 1000.0, np.float32)
    out = sw(cols)
    incident = 1000.0 * np.maximum(cols["coszen"], 0)
    np.testing.assert_allclose(out["swdnb"], incident, rtol=1e-6)
    np.testing.assert_allclose(out["rthratensw"], np.broadcast_to(incident, (NZ, N)), rtol=1e-6)
    lw = _artefact(tmp_path / "lw", LW_IN, LW_OUT)
    manifest = json.loads((lw / "manifest.json").read_text())
    manifest["training"]["sw_scale"] = "incident"
    (lw / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(launch.NNConfigError, match="sw_scale"):
        substitute.ColumnEmulator(lw, "lw", _settings())


def test_incident_scaled_fallback_takes_the_unscaled_scheme_and_night_never_falls_back(tmp_path):
    import json
    path = _artefact(tmp_path / "sw", SW_IN, SW_OUT, in_max=1.5)
    manifest = json.loads((path / "manifest.json").read_text())
    manifest["training"]["sw_scale"] = "incident"
    (path / "manifest.json").write_text(json.dumps(manifest))
    sw = substitute.ColumnEmulator(path, "sw", _settings())
    cols = _columns()
    cols["solcon"] = np.full(N, 1000.0, np.float32)
    night = cols["coszen"] <= 0
    assert night[0] and not night[7]
    cols["p"][:, 0] = 5.0   # out of range, but at night: dark, no scheme call
    out = sw(cols, lambda: pytest.fail("a night column sent the call to the scheme"))
    assert sw.scheme_calls == 0 and np.all(out["swdnb"][night] == 0)
    cols["p"][:, 7] = 5.0   # out of range by day: the scheme's own values, not scaled
    scheme = {"rthratensw": np.full((NZ, N), 9.0, np.float32), "swdnb": np.full(N, 9.0, np.float32)}
    out = sw(cols, lambda: scheme)
    assert sw.scheme_calls == 1
    assert out["swdnb"][7] == 9.0 and np.all(out["rthratensw"][:, 7] == 9.0)
    assert out["swdnb"][0] == 0.0
    day = (~night) & (np.arange(N) != 7)
    incident = 1000.0 * cols["coszen"]
    np.testing.assert_allclose(out["swdnb"][day], incident[day], rtol=1e-6)
