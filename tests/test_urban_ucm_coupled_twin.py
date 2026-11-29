"""The SLUCM's coupled after_lsm against the compiled host twin, bitwise,
with and without an URB_PARAM file.

The GPU driver's own ``after_lsm`` call (``UrbanCoupler`` -> ``urban_ucm``)
is spied on: its inputs are copied to the host, the real call runs, and the
same inputs go through ``urban_ucm_host.cpp``'s ``ucm_host_noah[mp]_after_lsm``
(the C++ twin of the same ``urban_ucm.cu`` source).  Every grid field the
kernel can write and every urban state plane must agree word for word, on
three consecutive steps (the state carries).  With ``urban_param_file`` the
NUDAPT arm runs (``urban_ucm_nudapt_parity`` grades the arm itself against
WRF); without it the twin runs the table-morphology path, as before.

Options 2 and 3 (BEP, BEP+BEM) have no host twin: their kernels are graded
against WRF's own fixtures (test_urban_bem_wrf471_parity.py and the BEP
oracle), which already carry the URB_PARAM morphology.
"""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

from conftest import requires_gpu

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))


@pytest.fixture(scope="module")
def twin(tmp_path_factory):
    from woof.verify.urban_ucm_host import HostTwin

    compiler = shutil.which(os.environ.get("CXX", "c++"))
    if compiler is None:
        pytest.skip("compiled SLUCM host twin needs a C++ compiler")
    output = tmp_path_factory.mktemp("slucm-coupled") / "liburban_ucm_host.so"
    subprocess.run([
        compiler, "-std=c++17", "-O2", "-fno-fast-math", "-ffp-contract=off",
        "-fPIC", "-shared", str(ROOT / "woof/core/kernels/urban_ucm_host.cpp"),
        "-o", str(output),
    ], check=True)
    return HostTwin(output)


def _bits(a):
    return np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)


def _compare_steps(twin, monkeypatch, driver, state, cfg, lsm, steps=3):
    """Run the driver ``steps`` times with the spy; return the compared words."""
    import cupy as cp

    from woof.core import urban_ucm
    from woof.verify import urban_ucm_host as host

    original = urban_ucm.after_lsm
    seen = {"calls": 0, "words": 0, "nudapt": None}
    host_arr = lambda a: np.ascontiguousarray(cp.asnumpy(cp.asarray(a)))

    def spy(st, params, *, lsm, fields, atmosphere, dt, itimestep, solar, cfg):
        get = urban_ucm._get
        p = urban_ucm.water_balance_params(
            params, getattr(cfg, "urban_water_balance", None))
        urban = host_arr(urban_ucm._urban_mask(st)).astype(np.int32)
        utype = host_arr(get(st, "utype_urb2d")).astype(np.int32)
        frc = host_arr(get(st, "frc_urb2d"))
        u1, v1 = host_arr(atmosphere["u"][0]), host_arr(atmosphere["v"][0])
        hrang = host_arr(urban_ucm._field(solar, "hrang", "omg"))
        fl = {n: host_arr(fields[n]).copy() for n in host._GRID_FIELDS}
        sp = {n: host_arr(get(st, n)).copy() for n, _ in urban_ucm.UCM_STATE_PLANES}
        kw = {}
        if lsm == 2:
            rural = urban_ucm._field(st, "rural")
            kw["rural"] = {n: host_arr(get(rural, n)) for n in host._NOAH_RURAL}
        else:
            p8w = atmosphere["p_interface"]
            kw["atmosphere"] = dict(
                temperature=host_arr(atmosphere["temperature"][0]),
                qv=host_arr(atmosphere["qv"][0]),
                p8w1=host_arr(p8w[0]), p8w2=host_arr(p8w[1]),
                dz1=host_arr(atmosphere["dz"][0]))
        nudapt, _ = urban_ucm._morph_table(st, params)
        seen["nudapt"] = nudapt
        if nudapt:
            kw["morphology"] = {n: host_arr(get(st, n)) for n in (
                "mh_urb2d", "stdh_urb2d", "lf_urb2d", "lp_urb2d", "hgt_urb2d",
                "lb_urb2d", "frc_urb2d")}
        jmonth = urban_ucm._jmonth(solar)
        original(st, params, lsm=lsm, fields=fields, atmosphere=atmosphere,
                 dt=dt, itimestep=itimestep, solar=solar, cfg=cfg)
        status = twin.after_lsm(
            p, lsm=lsm, urban=urban, utype=utype, frc=frc, u1=u1, v1=v1,
            hrang=hrang, fields=fl, state=sp, dt=dt, jmonth=jmonth, **kw)
        assert status == 0
        for n, want in fl.items():
            got = host_arr(fields[n])
            assert np.array_equal(_bits(got), _bits(want)), f"field {n}"
            seen["words"] += got.size
        for n, want in sp.items():
            got = host_arr(get(st, n))
            assert np.array_equal(_bits(got), _bits(want)), f"state {n}"
            seen["words"] += got.size
        seen["calls"] += 1

    monkeypatch.setattr(urban_ucm, "after_lsm", spy)
    for _ in range(steps):
        driver.compute(state, cfg)
    assert seen["calls"] == steps
    return seen


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("lsm", (2, 4))
@pytest.mark.parametrize("with_file", (False, True))
def test_coupled_after_lsm_matches_the_host_twin_bitwise(
        twin, monkeypatch, tmp_path, lsm, with_file):
    from test_urban_param_runs import _driver, _write_param

    extra = {"sf_surface_physics": lsm} if lsm != 2 else {}
    path = ""
    if with_file:
        _, cfg, probe = _driver(1, **extra)
        ny, nx = probe.fields["tsk"].shape
        path = _write_param(tmp_path / "geo_em.d01.nc", ny, nx, dx=cfg.dx)
    state, cfg, driver = _driver(1, path, **extra)
    seen = _compare_steps(twin, monkeypatch, driver, state, cfg, lsm)
    assert seen["nudapt"] == (1 if with_file else 0)
    assert seen["words"] > 1000
