"""Hex digital filter initialisation (woof.hex.dfi), WRF's details around the filter, host side.

WRF's backward pass runs without diffusion and damping (dfi_bck_init); dfi_savehydmeteors = 1 filters water
vapour only and restores saturation where the analysis was saturated (dfi_save_arrays, dfi_array_reset); the
surface fields WRF resets after the forward pass (the WRF route's dfi_reset.cu); the first frame's surface pressure
from the filtered state; and the &dfi_control and woof go doors.  No card.
"""
from __future__ import annotations

import pickle
from argparse import Namespace
from dataclasses import dataclass, replace as dc_replace
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex import dfi


# ---------------------------------------------------------------------------
# the backward leg's dycore: WRF's dfi_bck_init switches
# ---------------------------------------------------------------------------
def test_backward_dycore_turns_wrfs_diffusion_and_damping_off_and_keeps_the_rest():
    from woof.hex.mpasphys.config_v842 import NativeMpasDycoreConfigV842
    config = NativeMpasDycoreConfigV842(config_horiz_mixing="2d_smagorinsky", config_visc4_2dsmag=0.05,
                                        config_mpas_cam_coef=2.0, config_xnutr=0.2, config_rayleigh_damp_u=True,
                                        config_smdiv=0.1, config_len_disp=120000.0, config_smagorinsky_coef=0.125)
    backward, switched = dfi.backward_dycore_config(config)
    assert backward.config_horiz_mixing == "off" and backward.config_visc4_2dsmag == 0.0
    assert backward.config_mpas_cam_coef == 0.0 and backward.config_xnutr == 0.0
    assert backward.config_rayleigh_damp_u is False
    # WRF keeps smdiv, epssm and its upwind advection in the backward pass
    for name in ("config_smdiv", "config_epssm_minimum", "config_epssm_maximum", "config_coef_3rd_order",
                 "config_monotonic", "config_dt", "config_number_of_sub_steps"):
        assert getattr(backward, name) == getattr(config, name), name
    assert switched["config_horiz_mixing"] == ["2d_smagorinsky", "off"]
    assert switched["config_xnutr"] == [0.2, 0.0] and "config_smdiv" not in switched
    backward.validate()
    # already off: nothing switched, the same configuration
    quiet, none = dfi.backward_dycore_config(backward)
    assert quiet is backward and none == {}


def test_backward_switches_skip_a_configuration_without_the_term():
    @dataclass(frozen=True)
    class _Plain:
        config_horiz_mixing: str = "2d_smagorinsky"
        config_smdiv: float = 0.1

    backward, switched = dfi.backward_dycore_config(_Plain())
    assert backward == _Plain(config_horiz_mixing="off") and list(switched) == ["config_horiz_mixing"]


def test_backward_leg_records_its_switches(tmp_path):
    from woof.hex.mpasphys.config_v842 import NativeMpasDycoreConfigV842
    leg = dfi.BackwardLeg(dfi.DfiOptions(dfi_opt=2), tmp_path)
    config = leg.dycore_config(NativeMpasDycoreConfigV842(config_horiz_mixing="2d_smagorinsky", config_xnutr=0.2))
    assert config.config_horiz_mixing == "off" and leg.switched["config_xnutr"] == [0.2, 0.0]


def test_the_runtime_hands_the_backward_leg_its_dycore_configuration():
    source = (Path(dfi.__file__).parent / "mpasphys" / "runtime_v842.py").read_text()
    block = source[source.index("if dfi_backward is not None:\n        # The DDFI/TDFI backward leg"):]
    block = block[:block.index("if str(layout.configs.get('config_IAU_option'")]
    assert "dycore_config=dfi_backward.dycore_config(dycore_config)" in block
    assert "scalar_names=names" in block
    # before the LES frame and the dycore factory read it
    assert source.index("dycore_config=dfi_backward.dycore_config(dycore_config)") < source.index(
        "if dycore_config.config_les_model != 'none' or dycore_config.config_mix_scalars:")


# ---------------------------------------------------------------------------
# dfi_savehydmeteors = 1
# ---------------------------------------------------------------------------
def _rslf_reference(p, t):
    """dfi_reset.cu dfi_rslf, term by term."""
    x = max(-80.0, t - 273.16)
    es = .611583699e3 + x * (.444606896e2 + x * (.143177157e1 + x * (.264224321e-1 + x * (.299291081e-3 + x * (
        .203154182e-5 + x * (.702620698e-8 + x * (.379534310e-11 + x * (-.321582393e-13))))))))
    es = min(es, p * .15)
    return .622 * es / (p - es)


def test_saturation_is_wrfs_rslf_at_hexs_temperature_and_pressure():
    exner = np.float32(0.95)
    qv = np.float32(0.008)
    theta_m = np.float32(290.0) * (1 + dfi.RVORD * qv)
    expected = _rslf_reference(1.0e5 * 0.95 ** (1004.5 / 287.0), 290.0 * 0.95)
    got = dfi._saturation(np.array([theta_m]), np.array([exner]), np.array([qv]))[0]
    assert got.dtype == np.float32 and got == pytest.approx(expected, rel=2e-5)


def test_saturated_flags_and_vapour_restore():
    exner = np.full(4, 0.95, np.float32)
    qs = float(dfi._saturation(np.full(1, 290.0, np.float32), exner[:1], np.zeros(1, np.float32))[0])
    qv = np.array([0.2 * qs, 1.5 * qs, 0.5 * qs, 0.5 * qs], np.float32)
    theta_m = (np.float32(290.0) * (1 + dfi.RVORD * qv)).astype(np.float32)
    qc = np.array([0.0, 0.0, 2e-6, 0.0], np.float32)
    qi = np.array([0.0, 0.0, 0.0, 5e-7], np.float32)
    flags = dfi.saturated_at(theta_m, exner, qv, qc, qi)
    # dry; supersaturated; cloud water above 1e-6; ice below 1e-6
    assert flags.tolist() == [False, True, True, False]
    assert dfi.saturated_at(theta_m, exner, qv).tolist() == [False, True, False, False]
    filtered = np.array([0.1 * qs, 0.9 * qs, 0.4 * qs, 0.4 * qs], np.float32)
    restored = dfi.saturate_vapour(theta_m, exner, filtered, flags)
    assert restored[0] == filtered[0] and restored[3] == filtered[3]
    for k in (1, 2):
        assert restored[k] == dfi._saturation(theta_m[k:k + 1], exner[k:k + 1], filtered[k:k + 1])[0]
    # never lowered
    assert (restored >= filtered).all()
    with pytest.raises(ValueError, match="saturation flags have shape"):
        dfi.saturate_vapour(theta_m, exner, filtered, flags[:2])


def test_keep_analysis_scalars_takes_only_the_vapour_from_the_filter():
    filtered = np.arange(12, dtype=np.float32).reshape(3, 2, 2)
    kept = -np.ones_like(filtered)
    out = dfi.keep_analysis_scalars(filtered, kept, 1)
    np.testing.assert_array_equal(out[1], filtered[1])
    np.testing.assert_array_equal(out[[0, 2]], kept[[0, 2]])
    assert (kept == -1).all()


class _Np:
    """numpy dressed as the card module for host tests of the filter's write path."""
    float32 = np.float32
    asnumpy = staticmethod(np.asarray)
    asarray = staticmethod(np.asarray)
    maximum = staticmethod(np.maximum)
    isfinite = staticmethod(np.isfinite)
    zeros_like = staticmethod(np.zeros_like)


@dataclass(slots=True)
class _State:
    rho: object
    rho_theta: object
    rho_u: object
    rho_w: object
    scalars: object
    time_seconds: float = 0.0


@dataclass(slots=True)
class _Atmosphere:
    state: _State
    saved: object = None


def _state(seed, levels=3, cells=4, edges=6, names=("qv", "qc", "qi", "nr")):
    rng = np.random.default_rng(seed)
    return _State(rho=(rng.random((levels, cells)) + 0.5).astype(np.float32),
                  rho_theta=(300 * rng.random((levels, cells)) + 1).astype(np.float32),
                  rho_u=rng.standard_normal((levels, edges)).astype(np.float32),
                  rho_w=rng.standard_normal((levels + 1, cells)).astype(np.float32),
                  scalars=(1e-3 * rng.standard_normal((len(names), levels, cells))).astype(np.float32))


class _Dycore:
    regional_v841 = None

    def __init__(self, state):
        self.atmosphere = _Atmosphere(state)

    def _rebuild_saved_diagnostics(self, candidate):
        s = candidate.state
        return SimpleNamespace(theta_m=s.rho_theta / s.rho, exner=np.full_like(s.rho, 0.95),
                               **{n: s.rho * 0 for n in dfi.SAVED_FIELDS if n not in ("theta_m", "exner")})


def test_savehydmeteors_filter_keeps_the_pass_starts_scalars_and_restores_saturation(tmp_path, monkeypatch):
    names = ["qv", "qc", "qi", "nr"]
    start, end = _state(1, names=names), _state(2, names=names)
    options = dfi.DfiOptions(dfi_opt=2, dfi_savehydmeteors=1)
    saturated = np.zeros(start.rho.shape, bool)
    saturated[0, 1] = True
    leg = dfi.DflFilter(options, tmp_path, window_seconds=7200, valid_seconds=0, saturated=saturated)
    leg.cp, leg.weights, leg.steps, leg.samples, leg.sums = _Np, np.ones(1, np.float32), 0, 0, {}
    leg.cursor = leg.total = leg.error = None
    monkeypatch.setattr(leg, "kernels", {"accumulate_fields": lambda *a: None, "advance_coefficient": lambda *a: None},
                        raising=False)
    monkeypatch.setattr(leg, "_rows", lambda pairs: (None, None))
    leg.sample(0, _Atmosphere(start))
    np.testing.assert_array_equal(leg.kept, np.maximum(start.scalars, 0))
    filtered = {name: getattr(end, name) for name in dfi.STATE_FIELDS}
    monkeypatch.setattr(leg, "filtered", lambda: dict(filtered))
    path = leg.finish(_Dycore(end), mesh=None, scalar_names=names)
    payload = pickle.loads(path.read_bytes())
    scalars = payload["fields"]["scalars"]
    for k in (1, 2, 3):
        np.testing.assert_array_equal(scalars[k], np.maximum(start.scalars[k], 0))
    theta_m = end.rho_theta / end.rho
    expected = dfi.saturate_vapour(theta_m, np.full_like(theta_m, 0.95), end.scalars[0], saturated)
    np.testing.assert_array_equal(scalars[0], expected)
    assert scalars[0][0, 1] >= end.scalars[0][0, 1]
    np.testing.assert_array_equal(np.delete(scalars[0].ravel(), 1), np.delete(end.scalars[0].ravel(), 1))
    # theta_m is held, as WRF holds t_2
    np.testing.assert_array_equal(payload["fields"]["rho_theta"], end.rho_theta)
    assert payload["filter"]["savehydmeteors"]["saturated_points"] == 1


def test_savehydmeteors_needs_a_vapour_scalar(tmp_path, monkeypatch):
    leg = dfi.DflFilter(dfi.DfiOptions(dfi_opt=1, dfi_savehydmeteors=1), tmp_path)
    leg.cp, leg.kept = _Np, np.zeros(1)
    state = _state(3, names=("qc", "qr"))
    monkeypatch.setattr(leg, "filtered", lambda: {n: getattr(state, n) for n in dfi.STATE_FIELDS})
    with pytest.raises(ValueError, match="no qv scalar"):
        leg.finish(_Dycore(state), mesh=None, scalar_names=["qc", "qr"])


def test_ddfi_backward_leg_with_savehydmeteors_starts_the_forward_pass_from_the_analysis_scalars(tmp_path):
    names = ["qv", "qc", "qi", "nr"]
    analysis = _state(4, names=names)
    @dataclass
    class _Saved:
        theta_m: object
        exner: object
        normal_velocity: object
        vertical_velocity: object

    saved = _Saved(theta_m=analysis.rho_theta / analysis.rho, exner=np.full_like(analysis.rho, 0.95),
                   normal_velocity=analysis.rho_u * 0, vertical_velocity=analysis.rho_w * 0)
    leg = dfi.BackwardLeg(dfi.DfiOptions(dfi_opt=2, dfi_bckstop_seconds=-600, dfi_savehydmeteors=1), tmp_path)
    mesh = SimpleNamespace(arrays=dict(fEdge=np.ones(3), fVertex=np.ones(3)))
    mesh.variables = mesh.arrays
    leg.reverse(mesh=mesh, state=analysis, saved=saved, profiles=None, limited_area=False, resumed=False,
                execution=None, scalar_names=names)
    np.testing.assert_array_equal(leg.kept, np.maximum(analysis.scalars, 0))
    qv, qc, qi = analysis.scalars[0], analysis.scalars[1], analysis.scalars[2]
    np.testing.assert_array_equal(leg.saturated, dfi.saturated_at(saved.theta_m, saved.exner, qv, qc, qi))

    class _Stepping(_Dycore):
        cp = _Np

        def _step_device_v841(self, **kwargs):
            s = self.atmosphere.state
            return SimpleNamespace(atmosphere=_Atmosphere(dc_replace(s, scalars=s.scalars + 1)))

    leg.run(_Stepping(dc_replace(analysis)), dt=300, steps=2, scalar_names=names, mesh=None, mass_loading=1)
    payload = pickle.loads((tmp_path / dfi.BACKWARD_NAME).read_bytes())
    np.testing.assert_array_equal(payload["fields"]["scalars"][0], analysis.scalars[0] + 1 + 1)
    np.testing.assert_array_equal(payload["fields"]["scalars"][1:], np.maximum(analysis.scalars[1:], 0))
    np.testing.assert_array_equal(payload["saturated"], leg.saturated)
    assert "config_horiz_mixing" not in payload["filter"]
    assert leg.receipt()["dycore_switched_off"] == {}


# ---------------------------------------------------------------------------
# WRF's surface reset
# ---------------------------------------------------------------------------
def _surface(seed, cells=5):
    rng = np.random.default_rng(seed)
    return dict(snow=rng.random(cells).astype(np.float32), snowh=rng.random(cells).astype(np.float32),
                snowc=np.array([0, 1, 0, 1, 0], np.float32), canwat=rng.random(cells).astype(np.float32),
                tsk=(270 + rng.random(cells)).astype(np.float32),
                tslb=(270 + rng.random((4, cells))).astype(np.float32),
                smois=rng.random((4, cells)).astype(np.float32))


def test_surface_reset_is_wrfs_rule():
    analysis, end = _surface(1), _surface(2)
    end["snowc"] = np.array([0, 0, 1, 1, 0], np.float32)
    out = dfi.reset_surface(analysis, end, save_hydrometeors=False)
    for name in ("snow", "snowh", "snowc", "canwat"):
        np.testing.assert_array_equal(out[name], np.maximum(end[name], analysis[name]))
    bare = out["snowc"] == 0
    assert bare.tolist() == [True, False, False, False, True]
    for name in ("tsk", "tslb", "smois"):
        expected = np.where(bare, analysis[name], end[name])
        np.testing.assert_array_equal(out[name], expected)
        assert out[name].dtype == np.float32
    every = dfi.reset_surface(analysis, end, save_hydrometeors=True)
    for name, value in analysis.items():
        np.testing.assert_array_equal(every[name], value)
    with pytest.raises(ValueError, match="surface reset holds"):
        dfi.reset_surface(analysis, {k: v for k, v in end.items() if k != "tsk"}, save_hydrometeors=False)


class _Session:
    """The physics session's field/put surface, over host arrays (solve cells)."""

    def __init__(self, pools):
        self.pools = {key: np.array(value, copy=True) for key, value in pools.items()}
        self.native = SimpleNamespace(_fields={key: None for key in pools})
        self.puts = []

    def field(self, pool, name, *, level=1):
        return self.pools[pool, name]

    def put(self, pool, name, value, *, level=1):
        self.puts.append((pool, name))
        self.pools[pool, name] = np.array(value, copy=True)


def _land_pools(surface):
    names = dict(dfi.SURFACE_WATER + dfi.SURFACE_SOIL)
    return {(("diag_physics" if wrf == "canwat" else "sfc_input"), names[wrf]): value
            for wrf, value in surface.items()}


def test_surface_fields_found_in_the_pools_ruc_only_with_ruc():
    session = _Session({**_land_pools(_surface(3)), ("diag_physics", "qvg"): np.zeros(5),
                        ("diag_physics", "keepfr3d"): np.zeros((4, 5))})
    noah = dfi.surface_fields(session, SimpleNamespace(configs={"config_lsm_scheme": "sf_noah"}))
    assert noah["tsk"] == ("sfc_input", "skintemp") and noah["canwat"] == ("diag_physics", "canwat")
    assert "qvg" not in noah
    ruc = dfi.surface_fields(session, SimpleNamespace(configs={"config_lsm_scheme": "sf_ruc"}))
    assert ruc["qvg"] == ("diag_physics", "qvg") and ruc["keepfr3dflag"] == ("diag_physics", "keepfr3d")
    assert dfi.surface_fields(_Session({}), SimpleNamespace(configs={})) == {}
    with pytest.raises(ValueError, match="no snowc"):
        dfi.surface_fields(_Session({("sfc_input", "skintemp"): np.zeros(5)}), SimpleNamespace(configs={}))


def test_filtered_start_resets_the_pools_before_the_physics_init():
    layout = SimpleNamespace(configs={"config_lsm_scheme": "sf_noah"})
    analysis, end = _surface(5), _surface(6)
    session = _Session(_land_pools(_surface(7)))
    insert = dfi.StartInsert.__new__(dfi.StartInsert)
    insert.payload = dict(options=dfi.DfiOptions(dfi_opt=2).receipt(), surface=dict(analysis=analysis, end=end))
    insert.receipt_block = {}
    insert.reset_surface(session, layout)
    expected = dfi.reset_surface(analysis, end, save_hydrometeors=False)
    assert session.pools["sfc_input", "skintemp"].tolist() == expected["tsk"].tolist()
    np.testing.assert_array_equal(session.pools["sfc_input", "smois"], expected["smois"])
    np.testing.assert_array_equal(session.pools["diag_physics", "canwat"], expected["canwat"])
    assert insert.receipt_block["surface_reset"]["fields"] == sorted(expected)
    # a start without a surface block (the backward leg's result) touches nothing
    plain = dfi.StartInsert.__new__(dfi.StartInsert)
    plain.payload, plain.receipt_block = dict(options={}), {}
    quiet = _Session(_land_pools(_surface(7)))
    plain.reset_surface(quiet, layout)
    assert quiet.puts == []


def test_a_forward_pass_keeps_the_surface_at_its_start_and_end(tmp_path, monkeypatch):
    layout = SimpleNamespace(configs={})
    session = _Session(_land_pools(_surface(8)))
    leg = dfi.DflFilter(dfi.DfiOptions(dfi_opt=1, dfi_fwdstop_seconds=600), tmp_path)
    leg.cp = _Np
    leg.capture_surface(session, layout)
    start = {k: v.copy() for k, v in leg.surface_start.items()}
    session.pools["sfc_input", "skintemp"] += 3
    state = _state(9)
    monkeypatch.setattr(leg, "filtered", lambda: {n: getattr(state, n) for n in dfi.STATE_FIELDS})
    payload = pickle.loads(leg.finish(_Dycore(state), mesh=None, scalar_names=["qv", "qc", "qi", "nr"],
                                      session=session, layout=layout).read_bytes())
    np.testing.assert_array_equal(payload["surface"]["analysis"]["tsk"], start["tsk"])
    np.testing.assert_array_equal(payload["surface"]["end"]["tsk"], start["tsk"] + 3)
    # the backward pass keeps none (no physics runs in it)
    back = dfi.DflFilter(dfi.DfiOptions(dfi_opt=3), tmp_path, window_seconds=3600, backward=True)
    back.capture_surface(session, layout)
    assert back.surface_start is None


def test_the_runtime_resets_the_surface_before_the_physics_init_and_diagnoses_psfc_after():
    source = (Path(dfi.__file__).parent / "mpasphys" / "runtime_v842.py").read_text()
    reset = source.index("dfi_insert.reset_surface(session,layout)")
    capture = source.index("dfi_filter.capture_surface(session,layout)")
    restore = source.index("receipt['moving_physics']=moving.restore_physics(")
    init = source.index("session.initialize()\n", reset)
    psfc = source.index("dfi_insert.diagnose_surface_pressure(session,layout)")
    first_frame = source.index("ResidentPhysicsGlue = resident_glue_type(config)")
    assert restore < capture < reset < init < psfc < first_frame
    assert "dfi_filter.finish(dycore, mesh=mesh, scalar_names=names, session=session, layout=layout)" in source


# ---------------------------------------------------------------------------
# the first frame's surface pressure
# ---------------------------------------------------------------------------
def test_surface_pressure_is_mpas_microphysics_diagnostic():
    zgrid = np.array([[100.0, 0.0], [300.0, 50.0], [600.0, 150.0]], np.float32)
    rho = np.array([[1.1, 1.2], [1.0, 1.1]], np.float32)
    zz = np.array([[1.0, 0.9], [1.0, 0.95]], np.float32)
    qv = np.array([[0.01, 0.0], [0.008, 0.0]], np.float32)
    pp = np.array([[50.0, -20.0], [40.0, -10.0]], np.float32)
    pb = np.array([[99000.0, 101000.0], [97000.0, 100000.0]], np.float32)
    got = dfi.diagnosed_surface_pressure(rho_zz=rho, zz=zz, zgrid=zgrid, qv=qv, pressure_p=pp, pressure_base=pb)
    for c in range(2):
        tem1, tem2 = zgrid[1, c] - zgrid[0, c], zgrid[2, c] - zgrid[1, c]
        rho1, rho2 = rho[0, c] * zz[0, c] * (1 + qv[0, c]), rho[1, c] * zz[1, c] * (1 + qv[1, c])
        expected = 0.5 * 9.80616 * tem1 * (rho1 - 0.5 * (rho2 - rho1) * tem1 / (tem1 + tem2)) + pp[0, c] + pb[0, c]
        assert got[c] == pytest.approx(expected, rel=1e-6)


def test_filtered_start_writes_the_surface_pressure_from_the_pools_state():
    levels, cells = 3, 4
    rng = np.random.default_rng(10)
    pools = {("state", "rho_zz"): rng.random((levels, cells)) + 0.5, ("mesh", "zz"): np.ones((levels, cells)),
             ("mesh", "zgrid"): np.cumsum(np.full((levels + 1, cells), 100.0), axis=0),
             ("state", "scalars"): 1e-3 * rng.random((2, levels, cells)),
             ("diag", "pressure_p"): rng.random((levels, cells)), ("diag", "pressure_base"): np.full((levels, cells), 9e4),
             ("diag", "surface_pressure"): np.zeros(cells)}
    session = _Session({k: np.asarray(v, np.float32) for k, v in pools.items()})
    insert = dfi.StartInsert.__new__(dfi.StartInsert)
    insert.payload, insert.receipt_block = {}, {}
    insert.diagnose_surface_pressure(session, SimpleNamespace(indices={("state", "index_qv"): 2}))
    expected = dfi.diagnosed_surface_pressure(
        rho_zz=session.pools["state", "rho_zz"], zz=session.pools["mesh", "zz"], zgrid=session.pools["mesh", "zgrid"],
        qv=session.pools["state", "scalars"][1], pressure_p=session.pools["diag", "pressure_p"],
        pressure_base=session.pools["diag", "pressure_base"])
    np.testing.assert_array_equal(session.pools["diag", "surface_pressure"], expected)
    assert insert.receipt_block["surface_pressure"]["diagnosed"] == "from the filtered state"


# ---------------------------------------------------------------------------
# the &dfi_control door
# ---------------------------------------------------------------------------
ANALYSIS = datetime(2026, 12, 20, 0)


def _namelist(tmp_path, dfi_control, extra=""):
    path = tmp_path / "namelist.input"
    path.write_text(f"{extra}&dfi_control\n{dfi_control}\n/\n")
    return path


def _dates(prefix, when):
    return (f" {prefix}_year = {when.year}, {prefix}_month = {when.month}, {prefix}_day = {when.day},"
            f" {prefix}_hour = {when.hour}, {prefix}_minute = {when.minute}, {prefix}_second = {when.second},\n")


def test_namelist_dfl_reads_the_stop_date_against_the_analysis(tmp_path):
    path = _namelist(tmp_path, " dfi_opt = 1, dfi_nfilter = 7, dfi_cutoff_seconds = 3600,\n"
                     + _dates("dfi_fwdstop", datetime(2026, 12, 20, 0, 40)))
    options = dfi.options_from_namelist(path, analysis=ANALYSIS)
    assert options == dfi.DfiOptions(dfi_opt=1, dfi_nfilter=7, dfi_cutoff_seconds=3600, dfi_fwdstop_seconds=2400)


def test_namelist_tdfi_with_start_and_savehydmeteors(tmp_path):
    start = ("&time_control\n start_year = 2026, start_month = 12, start_day = 20, start_hour = 0,"
             " start_minute = 0, start_second = 0,\n/\n")
    path = _namelist(tmp_path, " dfi_opt = 3, dfi_nfilter = 7, dfi_savehydmeteors = 1, dfi_cutoff_seconds = 3600,\n"
                     + _dates("dfi_bckstop", datetime(2026, 12, 19, 23, 20))
                     + _dates("dfi_fwdstop", datetime(2026, 12, 20, 0, 20)), extra=start)
    options = dfi.options_from_namelist(path, analysis=ANALYSIS)
    assert options == dfi.DfiOptions(dfi_opt=3, dfi_savehydmeteors=1, dfi_bckstop_seconds=-2400,
                                     dfi_fwdstop_seconds=1200)
    with pytest.raises(ValueError, match="this run's analysis is 2026-12-21_00:00:00"):
        dfi.options_from_namelist(path, analysis=datetime(2026, 12, 21))


@pytest.mark.parametrize("body, extra, message", [
    (" dfi_opt = 2, dfi_constant_bc = .true.,\n", "", "dfi_constant_bc"),
    (" dfi_opt = 1,\n", "&domains\n time_step_dfi = 60,\n/\n", "time_step_dfi = 60 is not run on hex"),
    (" dfi_opt = 1,\n", "&time_control\n restart = .true.,\n/\n", "restart"),
    (" dfi_opt = 2,\n", "&dynamics\n moist_adv_dfi_opt = 1,\n/\n", "moist_adv_dfi_opt"),
    (" dfi_opt = 1, dfi_bogus = 3,\n", "", "dfi_bogus"),
])
def test_namelist_keys_hex_does_not_run_are_refused_by_name(tmp_path, body, extra, message):
    dates = _dates("dfi_bckstop", datetime(2026, 12, 19, 23)) + _dates("dfi_fwdstop", datetime(2026, 12, 20, 1))
    with pytest.raises(ValueError, match=message):
        dfi.options_from_namelist(_namelist(tmp_path, body + dates, extra), analysis=ANALYSIS)


def test_namelist_off_and_output_keys(tmp_path):
    assert dfi.options_from_namelist(_namelist(tmp_path, " dfi_opt = 0,\n"), analysis=ANALYSIS) is None
    body = (" dfi_opt = 1, dfi_write_filtered_input = .false., dfi_write_dfi_history = .true., dfi_time_dim = 50,\n"
            + _dates("dfi_fwdstop", datetime(2026, 12, 20, 1)))
    assert dfi.options_from_namelist(_namelist(tmp_path, body), analysis=ANALYSIS).dfi_fwdstop_seconds == 3600
    with pytest.raises(ValueError, match="no &dfi_control"):
        path = tmp_path / "other.input"
        path.write_text("&domains\n/\n")
        dfi.options_from_namelist(path, analysis=ANALYSIS)


def test_resolve_options_takes_one_source(tmp_path):
    path = _namelist(tmp_path, " dfi_opt = 1,\n" + _dates("dfi_fwdstop", datetime(2026, 12, 20, 1)))
    text = "&nhyd_model\nconfig_start_time='2026-12-20_00:00:00'\n/\n"
    options = dfi.resolve_options(Namespace(dfi_namelist=path, init=None, start_time=None), text)
    assert options == dfi.DfiOptions(dfi_opt=1)
    with pytest.raises(ValueError, match="drop --dfi-opt"):
        dfi.resolve_options(Namespace(dfi_namelist=path, dfi_opt=1, init=None, start_time=None), text)
    assert dfi.resolve_options(Namespace(dfi_opt=2), text) == dfi.DfiOptions(dfi_opt=2)


def test_forecast_door_reads_the_namelist_flag():
    import argparse
    from woof.hex.forecast_door import add_forecast_arguments
    parser = argparse.ArgumentParser()
    add_forecast_arguments(parser)
    assert parser.parse_args([]).dfi_namelist is None
    assert parser.parse_args(["--dfi-namelist", "n.input"]).dfi_namelist == Path("n.input")
    assert parser.parse_args(["--dfi-savehydmeteors", "1"]).dfi_savehydmeteors == 1


# ---------------------------------------------------------------------------
# woof go
# ---------------------------------------------------------------------------
def _go(tmp_path, *, domain_extra="", shared=""):
    from tests.test_go_hex import _args, _write
    from woof import go_hex
    return go_hex.plan(_args(str(_write(tmp_path, domain_extra=domain_extra, shared=shared))))


def test_go_runs_dfl_through_the_forecast_door(tmp_path):
    value = _go(tmp_path, shared="[shared]\ndfi_opt = 1\ndfi_nfilter = 7\ndfi_fwdstop_seconds = 2400\n"
                                 "dfi_bckstop_seconds = 0\ntime_step_dfi = -1\ndfi_write_filtered_input = true\n")
    argv = value["regional_argv"]
    assert "--forecast-arg=--dfi-opt=1" in argv and "--forecast-arg=--dfi-nfilter=7" in argv
    assert "--forecast-arg=--dfi-fwdstop-seconds=2400" in argv
    assert not any("bckstop" in item or "time-step-dfi" in item for item in argv)


def test_go_without_the_filter_adds_nothing(tmp_path):
    value = _go(tmp_path, shared="[shared]\ndfi_opt = 0\ndfi_nfilter = 3\n")
    assert not any("dfi" in item for item in value["regional_argv"])


@pytest.mark.parametrize("domain_extra, shared, message", [
    ("", "[shared]\ndfi_opt = 2\ndfi_bckstop_seconds = -3600\n", "limited-area region"),
    ("mp_physics = 8", "[shared]\ndfi_opt = 1\n", "physics selectors"),
    ("", "[shared]\ndfi_opt = 1\ntime_step_dfi = 60\n", "time_step_dfi = 60"),
    ("", "[shared]\ndfi_opt = 1\ndfi_nfilter = 9\n", "dfi_nfilter must be 0..8"),
    ("dfi_opt = 1", "[shared]\ndfi_opt = 0\n", "a hex mesh runs one digital filter"),
])
def test_go_dfi_refusals(tmp_path, domain_extra, shared, message):
    from woof import go_hex
    with pytest.raises(go_hex.HexGoRefusal, match=message):
        _go(tmp_path, domain_extra=domain_extra, shared=shared)
