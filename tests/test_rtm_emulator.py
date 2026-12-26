"""woof.rtm.emulator: the opt-in CRTM forward + K-matrix emulator (observation space).

What is asserted:

- **Manifest:** an ``mlp-npz`` artefact with ``training.crtm_emulator`` loads
  (numpy runner), its outputs unpack to Tb and K (``kq`` from the ln-w form);
  a column model that is not a CRTM emulator, or whose fields disagree with
  its declared layers/channels, is refused.
- **Fallback:** a column outside the trained range, or with a non-finite
  input, is simulated by the real CRTM (here a stand-in), and counted; a
  sensor, channel or layer count the artefact lacks goes to CRTM whole.
- **Exact mode:** ``GPUWM_WRF_EXACT=1`` refuses the operator, ``analyse``'s
  ``rtm_emulator`` (before any file is read) and ``woof var --rtm-emulator``.
- **Receipt:** the artefact's name and SHA-256, the counts and the spot
  check's Tb/K errors against the stand-in.
- **TL/AD:** the radiance term built from the emulator's K is adjoint to
  1e-13 through ``VarCost``'s chain and passes ``da_check_gradient``'s Taylor
  test, as with CRTM's K.
- The hex profile adapter and the regrid onto an emulator's level grid.

No CRTM and no trained artefact are needed: the artefacts are small random
MLPs written in the test (tools/crtm_emulator.py trains real ones).
"""

from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
import pytest

from woof.rtm import emulator as em
from woof.rtm.profiles import Profiles, profiles_from_hex_state, standard_ozone_ppmv

WHEN = datetime(2026, 10, 28, 12, tzinfo=timezone.utc)


def _profiles(n, nlay, rng, *, t_shift=0.0):
    lev = np.broadcast_to(np.linspace(50.0, 1000.0, nlay + 1), (n, nlay + 1)).copy()
    lay = 0.5 * (lev[:, 1:] + lev[:, :-1])
    t = np.broadcast_to(np.linspace(210.0, 290.0, nlay), (n, nlay)) + rng.normal(0, 1, (n, nlay)) + t_shift
    w = np.broadcast_to(np.geomspace(3e-3, 12.0, nlay), (n, nlay)) * np.exp(rng.normal(0, 0.1, (n, nlay)))
    one = np.ones(n)
    return Profiles(level_pressure_hpa=lev, pressure_hpa=lay, temperature_k=t, water_vapour_gkg=w,
                    ozone_ppmv=standard_ozone_ppmv(lay), land_fraction=0 * one, water_fraction=one,
                    snow_fraction=0 * one, ice_fraction=0 * one, skin_temperature_k=290.0 + rng.normal(0, 1, n),
                    wind_speed_ms=5.0 * one, wind_direction_deg=90.0 * one, surface_altitude_m=0 * one)


def _artefact(tmp_path, *, nlay=6, channels=(8, 9), hidden=(8,), seed=0, wide=False, name="tiny", schema=em.SCHEMA):
    from woof.nn.manifest import write_mlp_artefact

    rng = np.random.default_rng(seed)
    inputs, outputs = em.field_specs(nlay, len(channels))
    n_in, n_out = sum(f.levels for f in inputs), sum(f.levels for f in outputs)
    widths = [n_in, *hidden, n_out]
    layers = [(rng.normal(0, 0.3, (b, a)), rng.normal(0, 0.1, b)) for a, b in zip(widths[:-1], widths[1:])]
    x = em.features(_profiles(200, nlay, rng), 30.0)
    lo, hi = x.min(axis=1), x.max(axis=1)
    pad = (hi - lo) + 1.0
    if wide:
        lo, hi = lo - 100 * pad, hi + 100 * pad
    else:
        lo, hi = lo - 0.5 * pad, hi + 0.5 * pad
    lo[[n_in - 7, n_in - 6, n_in - 5, n_in - 4]] = 0.0   # the surface fractions: [0, 1]
    hi[[n_in - 7, n_in - 6, n_in - 5, n_in - 4]] = 1.0
    out_std = np.ones(n_out)
    out_mean = np.zeros(n_out)
    out_mean[:len(channels)] = 250.0
    out_std[:len(channels)] = 10.0
    return write_mlp_artefact(tmp_path / name, name=name, inputs=inputs, outputs=outputs, layers=layers,
                              activation="tanh", input_mean=x.mean(axis=1),
                              input_std=np.maximum(x.std(axis=1), 1e-3), output_mean=out_mean, output_std=out_std,
                              input_min=lo, input_max=hi,
                              training={"crtm_emulator": {"schema": schema, "sensor": "abi_g16",
                                                          "channels": list(channels), "layers": nlay,
                                                          "jacobian": "direct"}})


class _FakeCRTM:
    """CRTM's ``simulate``/``channels`` with a fixed linear K; counts the columns it is asked for."""

    def __init__(self, channels=(8, 9, 10, 14)):
        self._ch = np.asarray(channels)
        self.columns = 0
        self.calls = []

    def channels(self, sensor):
        return self._ch.copy()

    def simulate(self, sensor, profiles, geometry, when, *, channels=None, jacobian=False):
        n, nz = profiles.temperature_k.shape
        nchan = len(channels)
        self.columns += n
        self.calls.append((sensor, n))
        kt = np.broadcast_to(np.linspace(0.0, 0.1, nz), (n, nchan, nz)).copy()
        kr = np.broadcast_to(-np.linspace(0.0, 0.5, nz), (n, nchan, nz)).copy()
        bt = 240.0 + 1e-3 * np.einsum("ncl,nl->nc", kt, profiles.temperature_k - 250.0)
        return SimpleNamespace(brightness_temperature=bt, k_temperature=kt, k_water_vapour=kr,
                               k_ozone=np.zeros_like(kt), k_skin_temperature=np.full((n, nchan), 0.2))


def _geometry(n):
    return {"sensor_zenith": np.full(n, 30.0), "sensor_scan": np.zeros(n), "sensor_azimuth": np.zeros(n),
            "solar_zenith": np.full(n, 100.0), "solar_azimuth": np.zeros(n), "latitude": np.zeros(n),
            "longitude": np.zeros(n)}


@pytest.fixture(autouse=True)
def _not_exact(monkeypatch):
    monkeypatch.delenv("GPUWM_WRF_EXACT", raising=False)


# ------------------------------------------------------------------ the artefact


def test_manifest_loads_and_unpacks(tmp_path):
    man = _artefact(tmp_path)
    fake = _FakeCRTM()
    op = em.EmulatedOperator(man.path.parent, crtm=fake, backend="numpy", spot_fraction=0.0)
    assert op.spec.sensor == "abi_g16" and op.spec.channels == (8, 9) and op.spec.layers == 6
    p = _profiles(5, 6, np.random.default_rng(1))
    sim = op.simulate("abi_g16", p, _geometry(5), WHEN, channels=[9], jacobian=True)
    assert fake.columns == 0
    assert sim.brightness_temperature.shape == (5, 1) and sim.k_temperature.shape == (5, 1, 6)
    assert sim.k_water_vapour.shape == (5, 1, 6) and sim.k_skin_temperature.shape == (5, 1)
    # the model's own outputs, by hand: kq is the ln-w output over w
    from woof.nn.models import NumpyColumnModel

    y = NumpyColumnModel(man)(em.features(p, 30.0))
    out = em.unpack(y, p, 2)
    np.testing.assert_allclose(sim.brightness_temperature[:, 0], out["bt"][:, 1], rtol=1e-12)
    np.testing.assert_allclose(sim.k_water_vapour[:, 0], out["kq"][:, 1], rtol=1e-12)
    np.testing.assert_allclose(out["kq"] * p.water_vapour_gkg[:, None, :],
                               y[2 + 12:2 + 24].T.reshape(5, 2, 6), rtol=1e-5)


def test_a_column_model_that_is_not_a_crtm_emulator_is_refused(tmp_path):
    man = _artefact(tmp_path, schema="something-else")
    with pytest.raises(em.EmulatorRefused, match="not a CRTM emulator"):
        em.EmulatedOperator(man.path.parent, crtm=_FakeCRTM(), backend="numpy")
    # fields that disagree with the declared layer count
    man = _artefact(tmp_path, nlay=6, name="mislabelled")
    import json

    raw = json.loads((man.path.parent / "manifest.json").read_text())
    raw["training"]["crtm_emulator"]["layers"] = 7
    (man.path.parent / "manifest.json").write_text(json.dumps(raw))
    with pytest.raises(em.EmulatorRefused, match="7 layers"):
        em.EmulatedOperator(man.path.parent, crtm=_FakeCRTM(), backend="numpy")


# ------------------------------------------------------------------ fallback


def test_out_of_range_columns_fall_back_to_crtm(tmp_path):
    man = _artefact(tmp_path)
    fake = _FakeCRTM()
    op = em.EmulatedOperator(man.path.parent, crtm=fake, backend="numpy", spot_fraction=0.0)
    rng = np.random.default_rng(2)
    p = _profiles(6, 6, rng)
    p.temperature_k[[1, 4], 3] = 400.0           # outside the trained range
    p.skin_temperature_k[5] = np.nan             # non-finite: Profiles accepts it, the emulator does not
    sim = op.simulate("abi_g16", p, _geometry(6), WHEN, channels=[8, 9], jacobian=True)
    assert fake.columns == 3
    r = op.emulator_receipt()
    assert r["counts"]["fallback_out_of_range"] == 3 and r["counts"]["emulated"] == 3
    want = fake.simulate("abi_g16", p.subset([1, 4]), _geometry(2), WHEN, channels=[8, 9], jacobian=True)
    np.testing.assert_allclose(sim.brightness_temperature[[1, 4]], want.brightness_temperature)
    np.testing.assert_allclose(sim.k_temperature[[1, 4]], want.k_temperature)
    assert np.all(np.isfinite(sim.brightness_temperature[[0, 2, 3]]))


def test_a_call_the_artefact_does_not_cover_goes_to_crtm_whole(tmp_path):
    man = _artefact(tmp_path)
    fake = _FakeCRTM()
    op = em.EmulatedOperator(man.path.parent, crtm=fake, backend="numpy", spot_fraction=0.0)
    rng = np.random.default_rng(3)
    op.simulate("ahi_himawari9", _profiles(4, 6, rng), _geometry(4), WHEN, channels=[8], jacobian=True)
    op.simulate("abi_g16", _profiles(3, 6, rng), _geometry(3), WHEN, channels=[8, 10], jacobian=True)
    op.simulate("abi_g16", _profiles(2, 7, rng), _geometry(2), WHEN, channels=[8], jacobian=True)
    assert fake.columns == 9
    assert op.emulator_receipt()["counts"]["fallback_not_emulated"] == 9


# ------------------------------------------------------------------ exact mode


def test_exact_mode_refuses_the_emulator(tmp_path, monkeypatch):
    man = _artefact(tmp_path)
    monkeypatch.setenv("GPUWM_WRF_EXACT", "1")
    with pytest.raises(em.EmulatorRefused, match="exact mode"):
        em.EmulatedOperator(man.path.parent, crtm=_FakeCRTM(), backend="numpy")
    from woof.da.var.analysis import analyse

    # refused before be.dat, ob.ascii or the first guess is read (none of them exists)
    with pytest.raises(em.EmulatorRefused, match="exact mode"):
        analyse(tmp_path / "be.dat", tmp_path / "ob.ascii", tmp_path / "fg", radiances=[object()],
                rtm_emulator=man.path.parent)


def test_var_cli_refuses_the_emulator_in_exact_mode_and_without_radiances(tmp_path, monkeypatch, capsys):
    from woof.cli import main

    man = _artefact(tmp_path)
    for name in ("be.dat", "ob.ascii", "fg"):
        (tmp_path / name).write_bytes(b"")
    base = ["var", "--be", str(tmp_path / "be.dat"), "--obs", str(tmp_path / "ob.ascii"), "--first-guess",
            str(tmp_path / "fg"), "--out", str(tmp_path / "out"), "--rtm-emulator", str(man.path.parent)]
    assert main(base) == 2
    assert "--rtm-emulator emulates CRTM for radiances" in capsys.readouterr().err
    scene = tmp_path / "scene"
    scene.mkdir()
    monkeypatch.setenv("GPUWM_WRF_EXACT", "1")
    assert main(base + ["--radiance-scene", str(scene)]) == 2
    assert "exact mode" in capsys.readouterr().err


# ------------------------------------------------------------------ the receipt


def test_receipt_records_the_artefact_counts_and_spot_check(tmp_path):
    man = _artefact(tmp_path)
    fake = _FakeCRTM()
    op = em.EmulatedOperator(man.path.parent, crtm=fake, backend="numpy", spot_fraction=0.25, seed=4)
    rng = np.random.default_rng(5)
    for n in (8, 12):
        op.simulate("abi_g16", _profiles(n, 6, rng), _geometry(n), WHEN, channels=[8, 9], jacobian=True)
    r = op.emulator_receipt()
    assert r["artefact"]["name"] == "tiny" and r["artefact"]["weights_sha256"] == man.weights_sha256
    assert r["artefact"]["manifest_sha256"] == man.manifest_sha256
    assert r["counts"] == {"calls": 2, "columns": 20, "emulated": 20, "fallback_out_of_range": 0,
                           "fallback_not_emulated": 0, "spot_checked": 2 + 3}
    assert fake.columns == 5
    spot = r["spot_check"]
    assert spot["fraction"] == 0.25 and spot["columns"] == 5 and spot["channels"] == [8, 9]
    assert len(spot["tb"]["rmse_k"]) == 2 and all(v > 0 for v in spot["tb"]["rmse_k"])
    assert len(spot["k_temperature"]["rel_rms"]) == 2 and len(spot["k_water_vapour_lnw"]["median_rel"]) == 2
    assert "not-wrf-identical" in r["label"] and r["backend"] == "numpy"
    # the same seed picks the same columns
    op2 = em.EmulatedOperator(man.path.parent, crtm=_FakeCRTM(), backend="numpy", spot_fraction=0.25, seed=4)
    rng = np.random.default_rng(5)
    for n in (8, 12):
        op2.simulate("abi_g16", _profiles(n, 6, rng), _geometry(n), WHEN, channels=[8, 9], jacobian=True)
    assert op2.emulator_receipt()["spot_check"] == spot


def test_k_errors_on_the_dominant_levels():
    true = np.zeros((1, 1, 5))
    true[0, 0] = [0.0, 0.05, 1.0, 0.5, 0.01]       # dominant: 1.0 and 0.5 (>= 10 % of the peak)
    model = true.copy()
    model[0, 0, 2] = 1.1                            # 10 % off on the peak
    model[0, 0, 0] = 0.5                            # a non-dominant level does not count
    e = em.k_errors(model, true)
    assert e["rel_rms"][0] == pytest.approx(0.1 / np.sqrt(1.25))


# ------------------------------------------------------------------ TL/AD


def test_the_radiance_term_from_emulated_k_is_adjoint_and_passes_the_gradient_check(tmp_path):
    from test_var_cost import case

    from woof.da.var import radiance as rad
    from woof.da.var.cost import VarCost, check_gradient

    b, xb, conv = case()
    nx, ny, nz = xb["t"].shape
    man = _artefact(tmp_path, nlay=nz, channels=(8, 9, 10), wide=True)
    op = em.EmulatedOperator(man.path.parent, crtm=_FakeCRTM(), backend="numpy", spot_fraction=0.0)
    rng = np.random.default_rng(6)
    n = 30
    prof = _profiles(n, nz, rng)
    sim = op.simulate("abi_g16", prof, _geometry(n), WHEN, channels=[8, 9, 10], jacobian=True)
    assert op.emulator_receipt()["counts"]["emulated"] == n
    i0, j0 = rng.integers(0, nx - 1, n), rng.integers(0, ny - 1, n)
    dx, dy = rng.uniform(0, 1, n), rng.uniform(0, 1, n)
    batch = rad.RadianceBatch(
        sensor="abi_g16", channels=np.array([8, 9, 10]), h=(i0, j0, dx, dy, 1 - dx, 1 - dy),
        kt=sim.k_temperature, kr=sim.k_water_vapour, q=rng.uniform(1e-5, 1.5e-2, (n, nz)),
        pressure_hpa=prof.pressure_hpa, obs=sim.brightness_temperature + 1.0, hx=sim.brightness_temperature,
        inv=rng.standard_normal((n, 3)), qc=np.ones((n, 3), int), error=rng.uniform(1.0, 3.0, (n, 3)))
    term = rad.RadianceTerm([batch], (nx, ny, nz))
    cost = VarCost.reference(b, xb, [conv, term])
    scale = float(np.std(term.tl(cost.u.apply(rng.standard_normal(cost.cv_size))["xa"])))
    batch.error = batch.error * scale
    term = rad.RadianceTerm([batch], (nx, ny, nz))
    cost = VarCost.reference(b, xb, [conv, term])
    v = rng.standard_normal(cost.cv_size)
    y = [rng.standard_normal(conv.d.size), rng.standard_normal(term.m)]
    hv = cost.vtoy(v)
    lhs = float(np.dot(hv[0], y[0]) + np.dot(hv[1], y[1]))
    rhs = float(np.dot(v, cost.vtoy_adj(y)))
    assert abs(lhs - rhs) / abs(lhs) <= 1e-13
    chk = check_gradient(cost, rng.uniform(-0.5, 0.5, cost.cv_size))
    assert abs(chk["best"] - 1.0) < 1e-6


# ------------------------------------------------------------------ adapters and runners


def test_hex_profiles_and_regrid_onto_an_emulator_grid():
    nz = 12
    p = np.geomspace(98000.0, 1500.0, nz)[None].repeat(3, axis=0)
    state = {"theta": np.linspace(295.0, 420.0, nz)[None].repeat(3, axis=0), "pressure": p,
             "qv": np.geomspace(1e-2, 3e-6, nz)[None].repeat(3, axis=0),
             "surface_pressure": np.array([99000.0, 99500.0, 100000.0]), "skintemp": np.full(3, 290.0),
             "u10": np.array([3.0, 0.0, -1.0]), "v10": np.array([4.0, 1.0, 0.0]), "xland": np.array([1.0, 2.0, 2.0]),
             "xice": np.array([0.0, 0.0, 1.0]), "snowc": np.array([0.5, 0.0, 0.0]), "ter": np.array([100.0, 0, 0])}
    prof = profiles_from_hex_state(state)
    assert prof.layers == nz and prof.pressure_hpa[0, 0] == pytest.approx(15.0)
    assert prof.land_fraction.tolist() == [0.5, 0.0, 0.0] and prof.snow_fraction.tolist() == [0.5, 0.0, 0.0]
    assert prof.ice_fraction.tolist() == [0.0, 0.0, 1.0]
    np.testing.assert_allclose(prof.water_vapour_gkg[:, -1], 10.0)
    sig_f = np.linspace(0.0, 1.0, 7)
    out = em.regrid_profiles(prof, ptop_hpa=50.0, sigma_half=0.5 * (sig_f[1:] + sig_f[:-1]), sigma_full=sig_f)
    assert out.layers == 6
    np.testing.assert_allclose(out.level_pressure_hpa[:, -1], [990.0, 995.0, 1000.0])
    np.testing.assert_allclose(out.level_pressure_hpa[:, 0], 50.0)
    assert np.all(np.diff(out.temperature_k[0][3:]) > 0)      # warmer toward the surface in the troposphere


def test_cupy_runner_matches_numpy(tmp_path):
    cupy = pytest.importorskip("cupy")
    try:
        if cupy.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("no CUDA device")
    except Exception:
        pytest.skip("CuPy without CUDA")
    from woof.nn.models import load_column_model

    man = _artefact(tmp_path)
    x = em.features(_profiles(50, 6, np.random.default_rng(7)), 30.0)
    a = load_column_model(man, backend="cupy")(x)
    b = load_column_model(man, backend="numpy")(x)
    assert isinstance(a, np.ndarray)
    np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-3)
