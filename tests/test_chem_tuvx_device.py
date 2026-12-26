"""TUV-x on the device (woof.chem_tuvx_device): the default for ``"photolysis": "tuvx"`` in the corrected mode on
CUDA and Metal (user decision 2026-12-17), against the host route (woof.chem_tuvx).

The kernels keep chem_tuvx.py's expressions in order (on the host backend's C++ build they give the host route's
words exactly), so the device rates differ from the host route's only through the libm's last bits (CUDA's
libdevice, Metal's vendor libm64), carried through the two-stream solve.  Each rate is held to ``RTOL`` of the
reaction's largest rate on its column, as the host route is held off glibc (tests/test_chem_tuvx_photolysis_rates.py).
Exact mode, strict numerics, ``WOOF_TUVX_HOST=1`` and ``"route": "host"`` keep the host route.
"""
import datetime
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from woof import chem_tuvx as tuvx
from woof import chem_tuvx_data as data
from woof.hex import chem_micm_hex

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = json.loads((ROOT / "tests" / "data" / "tuvx_oracle" / "fixtures.json").read_text())
CONFIG = json.loads((ROOT / "tools" / "tuvx_oracle" / "photolysis.json").read_text())
TUVX_CONFIG = ROOT / "tools" / "tuvx_oracle" / "photolysis.json"
MECHANISM = ROOT / "tests" / "data" / "micm_oracle" / "chempas_a_chapman_nox.yaml"
REACTIONS = {"jO2": "O2+hv->O+O", "jO3_O": "O3+hv->O2+O(3P)", "jO3_O1D": "O3+hv->O2+O(1D)",
             "jNO2": "NO2+hv->NO+O(3P)"}
START = datetime.datetime(2021, 6, 21, 10, 0)
NZ, NC, DT = 6, 9, 60.0
#: relative to the reaction's largest rate on the column
RTOL = 1.0e-12


def _root():
    root = os.environ.get(data.ENV_ROOT) or data.cache_root()
    if not all((Path(root) / f).is_file() for f in data.FILES):
        return None
    return data.ensure(root=root)


def _device():
    from woof.backend import active
    if active() not in ("cuda", "mlx"):
        pytest.skip("the device route runs on CUDA and Metal")
    return pytest.importorskip("cupy")


def _words(values):
    return np.array([float.fromhex(w) for w in values], dtype=np.float64)


@pytest.fixture(scope="module")
def core():
    root = _root()
    if root is None:
        pytest.skip("the pinned TUV-x data are not cached here (woof.chem_tuvx_data.ensure() fetches them)")
    return tuvx.Tuvx(CONFIG, root=root)


def _close(got, want, what):
    assert got.shape == want.shape, what
    assert np.all(np.isfinite(got)), what
    scale = np.maximum(np.abs(want).max(axis=-1, keepdims=True), np.finfo(np.float64).tiny)
    worst = float((np.abs(got - want) / scale).max())
    print(f"{what}: worst {worst:.3g} of the column's largest rate")
    assert worst <= RTOL, (what, worst)


@pytest.mark.parametrize("fixture", FIXTURES["fixtures"], ids=[f["layout"] for f in FIXTURES["fixtures"]])
def test_the_device_rates_are_the_oracles(core, fixture):
    """Every case of every layout of the TUV-x oracle (tests/data/tuvx_oracle/fixtures.json), held to RTOL."""
    cp = _device()
    from woof.chem_tuvx_device import DeviceTuvx
    cases = fixture["cases"]
    stack = lambda key: np.array([_words(c[key]) for c in cases])  # noqa: E731
    sza = np.array([float.fromhex(c["solar_zenith_angle_deg"]) for c in cases])
    esd = np.array([float.fromhex(c["earth_sun_distance_au"]) for c in cases])
    args = (stack("height_edges_km"), stack("temperature"), stack("air_layer"), stack("O2_layer"),
            stack("O3_layer"), sza, esd)
    got = DeviceTuvx(core).run(*args)
    for name in core.reactions:
        want = np.array([_words(c["photolysis_rate_constants_s-1"][name]) for c in cases])
        _close(cp.asnumpy(got[name]), want, name)


def test_thin_o2_columns_take_the_top_rows_cross_section(core):
    """O2 slant columns below the Schumann-Runge fit's range at every edge (``ktop == 0``): the host's
    ``xs[c, ktop - 1:]`` is NumPy's top row, and the device reads the same row (not the previous column's)."""
    cp = _device()
    from woof.chem_tuvx_device import DeviceTuvx
    cases = FIXTURES["fixtures"][0]["cases"]
    stack = lambda key: np.array([_words(c[key]) for c in cases])  # noqa: E731
    sza = np.array([float.fromhex(c["solar_zenith_angle_deg"]) for c in cases])
    esd = np.array([float.fromhex(c["earth_sun_distance_au"]) for c in cases])
    args = (stack("height_edges_km"), stack("temperature"), stack("air_layer"), stack("O2_layer") * 1.0e-20,
            stack("O3_layer"), sza, esd)
    want = core.run(*args)
    got = DeviceTuvx(core).run(*args)
    for name in core.reactions:
        _close(cp.asnumpy(got[name]), np.asarray(want[name]), name)


def _columns(rng, cp):
    z = np.linspace(0, 20000, NZ + 1)[:, None] * np.ones(NC)
    p = 101325 * np.exp(-0.5 * (z[1:] + z[:-1]) / 8000) * (1 + 0.01 * rng.standard_normal((NZ, NC)))
    T = 290 - 6.5e-3 * 0.5 * (z[1:] + z[:-1]) + rng.standard_normal((NZ, NC))
    return {"temperature": cp.asarray(T), "pressure": cp.asarray(p), "rho_dry": cp.asarray(p / (287.0 * T)),
            "z_interface": cp.asarray(z)}


def _runtime(tmp_path, root, **kwargs):
    raw = {"schema": "gpuwm-hex.chemistry/v1",
           "micm": {"micm_file": str(MECHANISM), "photolysis": "tuvx",
                    "tuvx": {"config": str(TUVX_CONFIG), "reactions": REACTIONS, "data": str(root)},
                    "initial_mass_mixing_ratio": {"O2": 0.231, "O3": 1e-6, "NO": 2e-9, "NO2": 5e-9}}}
    path = tmp_path / "chemistry.json"
    path.write_text(json.dumps(raw))
    return chem_micm_hex.HexMicmChemistry(path, raw, "0" * 64, nlev=NZ, ncells=NC, offset=0, start_time=START,
                                          dt=DT, lat_deg=np.linspace(-60, 70, NC),
                                          lon_deg=np.linspace(-170, 170, NC), **kwargs)


def test_a_hex_step_takes_the_device_rates_tiled_or_not(tmp_path, monkeypatch, core):
    """The corrected mode's default on CUDA and Metal: the rates a step hands MICM are the host route's within
    RTOL, and the same words whatever the tiling (every column is its own calculation)."""
    cp = _device()
    from woof import chem_tuvx_device
    from woof.determinism import FORCING
    for name, _value in FORCING:                 # the battery's strict numerics keep the host route
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv(chem_micm_hex.TUVX_HOST_ENV, raising=False)
    rt = _runtime(tmp_path, _root())
    assert rt.tuvx_route()[0] == "device"
    rng = np.random.default_rng(5)
    cols = _columns(rng, cp)
    conc = cp.asarray(rng.uniform(1e-6, 1e-4, (NZ * NC, len(rt.rows))))
    on_device = cp.asnumpy(rt._params(DT, DT, columns=cols, conc=conc))
    monkeypatch.setattr(chem_tuvx_device, "tile_columns", lambda ncol, nz, nbin, **_: 4)   # 4, 4 and 1 columns
    tiled = cp.asnumpy(rt._params(DT, DT, columns=cols, conc=conc))
    assert tiled.tobytes() == on_device.tobytes()
    monkeypatch.setenv(chem_micm_hex.TUVX_HOST_ENV, "1")
    assert rt.tuvx_route() == ("host", "WOOF_TUVX_HOST=1")
    on_host = cp.asnumpy(rt._params(DT, DT, columns=cols, conc=conc))
    photo = [i for i, label in enumerate(rt.mech.parameters) if label.startswith("PHOTO.")]
    assert photo
    for i in photo:
        got, want = on_device[:, i].reshape(NZ, NC).T, on_host[:, i].reshape(NZ, NC).T
        _close(got, want, rt.mech.parameters[i])
    assert rt.receipt()["tuvx_route"] == {"route": "host", "reason": "WOOF_TUVX_HOST=1"}


def test_exact_mode_and_the_flags_keep_the_host_route(monkeypatch):
    from woof.backend import active
    rt = object.__new__(chem_micm_hex.HexMicmChemistry)
    rt.settings = {"tuvx": {"route": "auto"}}
    monkeypatch.delenv(chem_micm_hex.TUVX_HOST_ENV, raising=False)
    from woof.determinism import FORCING
    for name, _value in FORCING:
        monkeypatch.delenv(name, raising=False)
    rt.physics_mode = "exact"
    assert rt.tuvx_route() == ("host", "exact mode")
    rt.physics_mode = "correct"
    want = "device" if active() in ("cuda", "mlx") else "host"
    assert rt.tuvx_route()[0] == want
    monkeypatch.setenv("WOOF_HEX_NUMERICS", "strict")
    assert rt.tuvx_route() == ("host", "strict numerics (WOOF_HEX_NUMERICS=strict)")
    monkeypatch.delenv("WOOF_HEX_NUMERICS")
    rt.settings = {"tuvx": {"route": "host"}}
    assert rt.tuvx_route() == ("host", "tuvx.route = host")
    rt.settings = {"tuvx": {"route": "device"}}
    rt.physics_mode = "exact"
    assert rt.tuvx_route() == ("host", "exact mode")
    rt.physics_mode = None
    monkeypatch.setenv(chem_micm_hex.TUVX_HOST_ENV, "1")
    assert rt.tuvx_route() == ("host", "WOOF_TUVX_HOST=1")


def test_tiles_fit_the_memory_share():
    from woof import chem_tuvx_device as dev
    per = dev.bytes_per_column(90, 156)
    assert dev.tile_columns(10_000, 90, 156, free_bytes=4 * per * 100) == 100
    assert dev.tile_columns(50, 90, 156, free_bytes=4 * per * 100) == 50
    assert dev.tile_columns(10_000, 90, 156, free_bytes=1) == 1


@pytest.mark.parametrize("top_m", [20000.0, 130000.0])
def test_the_columns_are_completed_on_the_device(top_m):
    """chem_micm_hex.tuvx_columns and the zenith angle on the device: the heights and the model levels'
    temperatures are the host's words (no libm), the US76 temperatures above the model top within an ulp (NumPy's
    interp may contract to a fused multiply-add, as Apple's build does), the layer columns above the model top
    and the angle within a few ulps (exp, acos)."""
    cp = _device()
    from woof.chem_tuvx_device import hex_columns
    rng = np.random.default_rng(3)
    nspec, io3 = 4, 2
    z = np.linspace(0, top_m, NZ + 1)[:, None] * np.ones(NC) + rng.uniform(0, 400, NC)
    p = 101325 * np.exp(-0.5 * (z[1:] + z[:-1]) / 8000)
    T = 290 - 6.5e-3 * 0.5 * (z[1:] + z[:-1]) + rng.standard_normal((NZ, NC))
    conc = rng.uniform(1e-6, 1e-4, (NZ * NC, nspec))
    cosz = np.r_[np.linspace(-1.2, 1.2, NC - 1), np.nan]
    got = [cp.asnumpy(a) for a in hex_columns(cp.asarray(z), cp.asarray(T.astype(np.float32)).astype(cp.float64),
                                               cp.asarray(p), cp.asarray(conc), io3, cp.asarray(cosz))]
    want = list(chem_micm_hex.tuvx_columns(z, T.astype(np.float32).astype(np.float64), p,
                                           conc[:, io3].reshape(NZ, NC)))
    want.append(np.degrees(np.arccos(np.clip(cosz, -1.0, 1.0))))
    assert got[0].tobytes() == want[0].tobytes()
    assert got[1][:, :NZ + 1].tobytes() == want[1][:, :NZ + 1].tobytes()
    np.testing.assert_allclose(got[1], want[1], rtol=2.3e-16, atol=0)
    for name, g, w in zip(("air", "O2", "O3", "sza"), got[2:], want[2:]):
        assert g.shape == w.shape, name
        np.testing.assert_allclose(g, w, rtol=4e-16 * 8, atol=0, equal_nan=True, err_msg=name)
