"""SMS-3DTKE in the resident LES frame (woof/hex/sms3dtke_frame.py).

A woof extension (docs/hex-km5.md). These tests drive the frame's begin and
tendencies on the tiny sphere with the MPAS dissipation routines stubbed
(they are MPAS's own, tested elsewhere): the closure's K reaches the frame,
the TKE bound is applied, unmixed scalars and padding stay untouched,
horizontal diffusion conserves on the closed mesh, TKE is clamped to
[0, tke_upper_bound],
and exact mode and a running PBL scheme are refused by name.
"""
from __future__ import annotations

from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from test_sms3dtke_hex import NZ, _column, _d, _h, _ops  # noqa: E402
from _les_mesh import build_tiny_mesh  # noqa: E402
from woof.hex import les_v841  # noqa: E402
from woof.hex.sms3dtke_frame import (  # noqa: E402
    Sms3dtkeLesV842, active, history_boundary_layer, refusal, settings_from,
    write_history_boundary_layer)
from woof.hex.sms3dtke_hex import Sms3dtkeSettings  # noqa: E402

NAMES = ("qv", "qc", "tke", "nr")
DT = 20.0


@pytest.fixture(scope="module")
def mesh():
    return build_tiny_mesh(2)


@pytest.fixture(scope="module")
def geom(mesh):
    return les_v841.les_geometry_from_mesh(mesh, dtype=np.float32)


def _frame(mesh, geom, calls):
    a = mesh.arrays
    nc, ne = a["nEdgesOnCell"].size, a["cellsOnEdge"].shape[0]
    les = Sms3dtkeLesV842.__new__(Sms3dtkeLesV842)
    les.cp, les.names, les.counts, les.halo = cp, NAMES, Counter(), None
    les.sms = Sms3dtkeSettings()
    les.closure = _ops(mesh, geom, les.sms)
    les.initialized = set()
    les.frame = dict(
        ncells=nc, nedges=ne, nvertlevels=NZ, dt=np.float32(DT), dynamics_substep=1,
        bn2=cp.zeros((NZ, nc + 1), cp.float32, order="F"),
        eddy_visc_horz=cp.zeros((NZ, nc + 1), cp.float32, order="F"),
        eddy_visc_vert=cp.full((NZ, nc + 1), 7.0, cp.float32, order="F"),
        tend_u_euler=cp.zeros((NZ, ne + 1), cp.float32, order="F"),
        tend_w_euler=cp.zeros((NZ + 1, nc + 1), cp.float32, order="F"))
    les.set = lambda name, value: les.initialized.add(name)
    les.exchange = lambda *_: None

    def dispatch(routine):
        calls.append(routine)
        if routine == "calculate_n2":
            les.frame["bn2"].fill(1e-4)
    les.dispatch = dispatch
    fzm = _d(np.linspace(0.4, 0.6, NZ + 1))
    les.vertical1d = dict(rdzw=None, rdzu=None, fzm=fzm, fzp=1 - fzm)
    les.mixed = tuple(i for i, n in enumerate(NAMES) if n != "nr")
    les.held = None
    les.tend_scalars = None
    surface = dict(ust=0.4, hfx=150.0, qfx=1e-4, br=-0.5, rmol=-0.01, wspd=5.0)
    les.surface = {k: cp.full(nc, v, cp.float32) for k, v in surface.items()}
    return les, nc, ne


def _inputs(mesh, nc, ne, padded, rng):
    col = _column(nc, rng=rng)
    zgrid = col["zgrid"]
    rdzw = 1.0 / np.diff(zgrid[:, 0])
    def pad(x):
        return np.concatenate([x, np.full(x.shape[:-1] + (1,), -9.0, np.float32)], axis=-1) if padded else x

    lon = np.arctan2(mesh.arrays["yCell"], mesh.arrays["xCell"])
    scalars = np.zeros((len(NAMES), NZ, nc), np.float32)
    scalars[0] = col["qv"]
    scalars[1] = 1e-4 * (1.5 + np.cos(lon))[None, :]  # vertically uniform, horizontally varying
    scalars[2] = col["tke"]
    scalars[2, 3, 5] = 5000.0  # above tke_upper_bound
    scalars[2, 4, 7] = -3.0  # below zero
    scalars[3] = 1e3
    coe = mesh.arrays["cellsOnEdge"]
    rho = col["rho"].astype(np.float32)
    state = SimpleNamespace(scalars=pad(scalars), rho=pad(rho))
    saved = SimpleNamespace(normal_velocity=pad(np.zeros((NZ, ne), np.float32)),
                            vertical_velocity=pad(np.zeros((NZ + 1, nc), np.float32)),
                            theta_m=pad((col["theta"] * (1 + 1.608 * col["qv"])).astype(np.float32)),
                            exner=None, pressure_perturbation=None)
    diag = SimpleNamespace(tangential_velocity=pad(np.zeros((NZ, ne), np.float32)),
                           h_edge=pad(0.5 * (rho[:, coe[:, 0]] + rho[:, coe[:, 1]])),
                           divergence=None, vorticity=None)
    winds = SimpleNamespace(u_p=pad(col["u"].astype(np.float32)), v_p=pad(col["v"].astype(np.float32)))
    def to(ns):
        return SimpleNamespace(**{k: None if v is None else cp.asarray(v) for k, v in vars(ns).items()})

    return to(state), to(saved), to(diag), to(winds), col, rdzw


@pytest.mark.parametrize("padded", [False, True])
def test_frame_runs_the_closure_and_returns_the_dycore_strides(mesh, geom, padded):
    calls = []
    les, nc, ne = _frame(mesh, geom, calls)
    state, saved, diag, winds, col, rdzw = _inputs(mesh, nc, ne, padded, np.random.default_rng(1))
    les.vertical1d.update(rdzw=_d(rdzw), rdzu=_d(np.r_[rdzw[0], 2 / (1 / rdzw[1:] + 1 / rdzw[:-1]), rdzw[-1]]))
    les.zz = cp.ones((NZ, nc), cp.float32)
    les.zgrid = _d(col["zgrid"])
    driver = SimpleNamespace(atmosphere=SimpleNamespace(reference=SimpleNamespace(pressure_base=None)))
    sources = SimpleNamespace(scalars=cp.zeros_like(state.scalars))
    les.begin(driver, state, saved, diag, SimpleNamespace(qtot=None), sources, 1, winds)
    assert calls == ["calculate_n2"]
    # tke_upper_bound applied at RK1 of the substep; the padding column untouched.
    assert float(state.scalars[2, 3, 5]) == 1000.0 and float(state.scalars[2, 4, 7]) == 0.0
    if padded:
        assert np.all(_h(state.scalars[..., -1]) == -9.0)
    np.testing.assert_array_equal(_h(les.frame["eddy_visc_horz"][:, :nc]), _h(les.closure.ws["kmh"]))
    assert np.all(_h(les.frame["eddy_visc_vert"]) == 0)
    seed = cp.zeros((NZ, ne + padded), cp.float32)
    tu, tw, tt = les.tendencies(seed, sources)
    assert calls == ["calculate_n2", "u_dissipation_3d", "w_dissipation_3d"]
    assert [x.shape for x in (tu, tw, tt)] == [(NZ, ne + padded), (NZ + 1, nc + padded), (NZ, nc + padded)]
    assert all(x.flags.c_contiguous for x in (tu, tw, tt))
    tend = _h(sources.scalars)
    if padded:
        assert np.all(tend[..., -1] == 0)
    tend = tend[..., :nc]
    assert np.all(tend[3] == 0), "number concentrations are not mixed (WRF's list)"
    assert np.all(np.isfinite(tend)) and np.all(np.isfinite(_h(tt)))
    # qc is uniform in the vertical: only horizontal diffusion acts, and it conserves on the sphere.
    area = mesh.arrays["areaCell"].astype(np.float64)
    budget = (tend[1].astype(np.float64) / rdzw[:, None] * area[None, :]).sum()
    scale = (np.abs(tend[1]).astype(np.float64) / rdzw[:, None] * area[None, :]).sum()
    assert scale > 0 and abs(budget) < 1e-4 * scale
    # The TKE source and production are present (the next step's clamp keeps TKE in bounds).
    assert np.abs(tend[2]).max() > 0
    # The surface heat flux warms the lowest level.
    assert float(tt[0, :nc].min()) > 0
    receipt = les.receipt(1)
    assert receipt["model"] == "sms_3dtke" and receipt["mpas_option"] is False


def test_history_boundary_layer_is_the_frames_pblh_and_one_based_kpbl(mesh, geom):
    les, nc, ne = _frame(mesh, geom, [])
    state, saved, diag, winds, col, rdzw = _inputs(mesh, nc, ne, False, np.random.default_rng(1))
    les.vertical1d.update(rdzw=_d(rdzw), rdzu=_d(np.r_[rdzw[0], 2 / (1 / rdzw[1:] + 1 / rdzw[:-1]), rdzw[-1]]))
    les.zz = cp.ones((NZ, nc), cp.float32)
    les.zgrid = _d(col["zgrid"])
    driver = SimpleNamespace(atmosphere=SimpleNamespace(reference=SimpleNamespace(pressure_base=None)))
    sources = SimpleNamespace(scalars=cp.zeros_like(state.scalars))
    les.begin(driver, state, saved, diag, SimpleNamespace(qtot=None), sources, 1, winds)
    hpbl, kpbl = les.boundary_layer()
    written = {}
    write_history_boundary_layer(les, written.__setitem__, lambda name: True)
    assert set(written) == {"hpbl", "kpbl"}
    assert isinstance(written["hpbl"], cp.ndarray) and isinstance(written["kpbl"], cp.ndarray)
    np.testing.assert_array_equal(_h(written["hpbl"]), _h(hpbl))
    np.testing.assert_array_equal(_h(written["kpbl"]), _h(kpbl))
    assert written["hpbl"].shape == written["kpbl"].shape == (nc,)
    assert float(written["hpbl"].max()) > 0, "the column's PBL top is found"
    assert 1 <= int(written["kpbl"].min()) and int(written["kpbl"].max()) <= NZ
    # module_diffusion_em.F's one-based KPBL is the level whose mid-height bounds the PBL top from above, the
    # level below it from beneath: independent of the kernel's index convention.
    level, top = _h(written["kpbl"]).astype(int), _h(written["hpbl"]).astype(np.float64)
    zgrid = np.asarray(col["zgrid"], np.float64)
    mid = 0.5 * (zgrid[:-1] + zgrid[1:]) - zgrid[0]
    cells = np.flatnonzero(level > 1)
    assert cells.size > 0
    np.testing.assert_array_less(mid[level[cells] - 2, cells] - 1e-2, top[cells])
    np.testing.assert_array_less(top[cells], mid[level[cells] - 1, cells] + 1e-2)
    assert history_boundary_layer(les)[1].dtype == cp.int32


def test_scalar_tendencies_are_formed_at_substep_one_and_held(mesh, geom):
    """As MPAS LES: les_models and scalar_dissipation_3d_les act at dynamics_substep 1 only."""
    les, nc, ne = _frame(mesh, geom, [])
    state, saved, diag, winds, col, rdzw = _inputs(mesh, nc, ne, False, np.random.default_rng(2))
    les.vertical1d.update(rdzw=_d(rdzw), rdzu=_d(np.r_[rdzw[0], 2 / (1 / rdzw[1:] + 1 / rdzw[:-1]), rdzw[-1]]))
    les.zz = cp.ones((NZ, nc), cp.float32)
    les.zgrid = _d(col["zgrid"])
    driver = SimpleNamespace(atmosphere=SimpleNamespace(reference=SimpleNamespace(pressure_base=None)))
    physics = cp.asarray(np.random.default_rng(3).standard_normal(state.scalars.shape).astype(np.float32) * 1e-6)

    def step(substep, sources):
        les.begin(driver, state, saved, diag, SimpleNamespace(qtot=None), sources, substep, winds)
        les.tendencies(cp.zeros((NZ, ne), cp.float32), sources)
        return _h(sources.scalars).astype(np.float64)

    one = step(1, SimpleNamespace(scalars=physics.copy()))
    increment = one - _h(physics)
    assert np.abs(increment).max() > 0
    # Substep 2 hands back the substep-1 tendency, whatever array it is given.
    two = step(2, SimpleNamespace(scalars=cp.zeros_like(physics)))
    np.testing.assert_array_equal(two, one)
    # The next step's substep 1 starts again from its physics tendency.
    again = step(1, SimpleNamespace(scalars=physics.copy()))
    np.testing.assert_allclose(again, one, rtol=1e-5, atol=1e-6 * np.abs(one).max())


def test_factory_and_halo(monkeypatch):
    from woof.hex import cuda_les_v842, sms3dtke_frame
    made = []
    monkeypatch.setattr(cuda_les_v842.ResidentLesV842, "__init__",
                        lambda self, *a: made.append(type(self).__name__))
    config = SimpleNamespace(config_les_model="sms_3dtke", config_pbl_scheme="off",
                             config_les_surface="varying")
    with pytest.raises(ValueError, match="exact mode"):
        sms3dtke_frame.resident_les_v842(None, None, None, config, ("tke",), None, physics_mode="exact")
    with pytest.raises(ValueError, match="TKE scalar"):
        sms3dtke_frame.resident_les_v842(None, None, None, config, ("qv",), None, physics_mode="correct")
    other = SimpleNamespace(config_les_model="3d_smagorinsky")
    assert type(sms3dtke_frame.resident_les_v842(None, None, None, other, ("qv",), None,
                                                 physics_mode="exact")) is cuda_les_v842.ResidentLesV842
    assert made == ["ResidentLesV842"]
    les = Sms3dtkeLesV842.__new__(Sms3dtkeLesV842)
    with pytest.raises(ValueError, match="partitioned"):
        les.bind_halo(object(), 10)


def test_refusals_and_settings():
    ok = SimpleNamespace(config_les_model="sms_3dtke", config_pbl_scheme="off", config_les_surface="none")
    assert active(ok) and refusal(ok, "correct") is None
    assert refusal(SimpleNamespace(**{**vars(ok), "config_les_surface": "varying"}), "correct") is None
    assert "exact mode" in refusal(ok, "exact")
    assert "PBL" in refusal(SimpleNamespace(**{**vars(ok), "config_pbl_scheme": "bl_ysu"}), "correct")
    assert "surface layer" in refusal(SimpleNamespace(**{**vars(ok), "config_les_surface": "specified"}), "correct")
    s = settings_from(SimpleNamespace(config_sms3dtke_c_k=0.2, config_sms3dtke_gen481=False))
    assert s.c_k == pytest.approx(0.2) and s.gen481 is False and s.c_s == pytest.approx(0.25)
    assert les_v841.les_label("sms_3dtke").endswith("not MPAS-A)")
    assert les_v841.les_model_from_cli("sms_3dtke") == "sms_3dtke"


def test_door_needs_pbl_off_and_names_the_extension():
    from woof.hex import forecast_door
    base = dict(surface="none", heat=0.0, moisture=0.0, drag=0.0, initial=None,
                horiz_mixing="2d_smagorinsky")
    assert "--pbl off" in forecast_door.les_flag_problem(model="sms_3dtke", pbl="ysu", **base)
    assert forecast_door.les_flag_problem(model="sms_3dtke", pbl="off", **base) is None
    assert "surface layer" in forecast_door.les_flag_problem(
        model="sms_3dtke", pbl="off", **{**base, "surface": "specified", "heat": 100.0})
    assert forecast_door.LES_MODEL_NATIVE["sms_3dtke"] == "sms_3dtke"
