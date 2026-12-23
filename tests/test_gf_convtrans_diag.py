"""Grell-Freitas runs WRF's convtrans_prep once per step, with its arrays.

WRF calls it once after the cumulus driver (module_first_rk_step_part1.F);
its averages are graded against WRF in tests/test_g3_diag.py.
"""
from types import SimpleNamespace as NS

import numpy as np
import pytest
from _run_config_fake import run_config_fake

from conftest import requires_gpu
from woof.config import RunConfig, validate_run_config
from woof.core.physics_inventory import cumulus_state_layout

AVERAGES = ("gd_cloud_a", "gd_cloud2_a", "qc_cu", "qi_cu", "gd_cldfr", "raincv_a", "raincv_b")
VERSIONS = ("gfl_873b414", "wrf_461")


@pytest.mark.parametrize("feedback", [False, True])
def test_an_admitted_cu_diag_gf_run_allocates_its_arrays(feedback):
    cfg = RunConfig(nx=16, ny=16, nz=30, dx=12000., dy=12000., ztop=16000., dt=60., run_seconds=0.,
                    cu_physics=3, cudt_minutes=0., cu_diag=1, cu_rad_feedback=feedback,
                    moist=True, mp_physics=8, bl_pbl_physics=1, sf_sfclay_physics=1)
    validate_run_config(cfg)
    assert set(AVERAGES) | {"g3_diag_clock"} <= set(cumulus_state_layout(cfg))


def _column(monkeypatch, *, version, cu_diag, feedback, steps=4):
    """``steps`` calls of the real adapter on one WRF oracle column: fields, diagnostic calls."""
    import cupy as cp
    from woof.core import g3, gf, gfl
    from woof.verify.gf_oracle import load_gf_oracle

    fixture = load_gf_oracle()
    col = int(np.flatnonzero(np.any(fixture.levels["rqicuten"] != 0, axis=1))[0])
    lev, sf = fixture.levels, fixture.surface
    grid = lambda name: cp.asarray(lev[name][col, :, None, None].copy())
    volume = grid("p")
    nz = volume.shape[0]
    atmosphere = {dst: grid(src) for dst, src in
                  (("u", "u"), ("v", "v"), ("temperature", "t"), ("qv", "qv"),
                   ("pressure", "p"), ("exner", "pi"), ("rho", "rho"), ("dz", "dz8w"))}
    atmosphere["p_interface"] = cp.concatenate((grid("p8w"), cp.zeros((1, 1, 1), cp.float32)))
    atmosphere["qc"] = cp.zeros_like(volume)
    atmosphere["qi"] = cp.zeros_like(volume)
    fields = {name: cp.asarray([[sf[name][col]]], cp.float32) for name in ("hfx", "qfx", "xland")}
    fields["kpbl"] = cp.asarray([[sf["kpbl"][col]]], cp.int32)
    state = NS(p=volume, ht=cp.asarray([[sf["ht"][col]]], cp.float32),
               w=cp.concatenate((grid("w"), cp.zeros((1, 1, 1), cp.float32))),
               qi=cp.zeros_like(volume), elapsed_seconds=0.)
    adapter = gf.GrellFreitas() if version == "wrf_461" else gfl.GrellFreitasLi()
    adapter.bind_driver(NS(rthratenlw=grid("rthraten"), rthratensw=cp.zeros_like(volume),
                           gf_rthdynten=grid("rthften"), gf_rqvdynten=grid("rqvften"),
                           gf_rthblten=grid("rthblten"), gf_rqvblten=grid("rqvblten")))
    calls, real = [], g3.run_g3_diag
    monkeypatch.setattr(g3, "run_g3_diag", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    dt = float(sf["dt"][col])
    cfg = run_config_fake(dt=dt, dx=float(sf["dx"][col]), nx=1, ny=1, nz=nz, cu_physics=3,
                          ishallow=int(sf["ishallow"][col]), clos_choice=int(sf["ichoice"][col]),
                          lightning_option=0, cu_diag=cu_diag, cu_rad_feedback=feedback,
                          convtrans_avglen_m=30., cu_gf_version=version)
    for step in range(steps):
        state.elapsed_seconds = step * dt
        adapter(atmosphere=atmosphere, fields=fields, state=state, cfg=cfg)
    return {name: cp.asnumpy(fields[name]) for name in AVERAGES}, len(calls)


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("feedback", [False, True])
@pytest.mark.parametrize("version", VERSIONS)
def test_cu_diag_runs_the_diagnostic_once_a_step(monkeypatch, version, feedback):
    words, calls = _column(monkeypatch, version=version, cu_diag=1, feedback=feedback)
    assert calls == 4
    assert np.any(words["gd_cloud_a"] != 0)


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("version", VERSIONS)
def test_cu_diag_does_not_move_the_feedback_averages(monkeypatch, version):
    with_diag, _ = _column(monkeypatch, version=version, cu_diag=1, feedback=True)
    without, _ = _column(monkeypatch, version=version, cu_diag=0, feedback=True)
    for name in AVERAGES:
        differ = int((with_diag[name].view("u4") != without[name].view("u4")).sum())
        assert differ == 0, (name, differ, float(with_diag[name].max()), float(without[name].max()))
