"""IFS gravity-wave drag (woof.core.ifs_gwd) word for word against OpenIFS CY48R1.1 itself.

The fixtures (tests/data/ifs_gwd_oracle, tools/ifs_gwd_oracle) are GWDRAG and GWDRAG_WMS run as the
objects of an OpenIFS CY48R1.1 build on 96 drawn columns (IFS L137 and an L69 subset): wave drag, low-level
blocking, undragged columns, non-orographic drag on and off by grid length.  ``gwdrag`` and
``gwdrag_wms`` must land on every output word on whichever backend runs them (CUDA, the host backend,
Metal).  The trig is glibc's with WOOF_GLIBC239_LIBM64=1 and correctly rounded otherwise; on these
columns both give the oracle's words (each call's argument is one where glibc rounds correctly).
"""
from __future__ import annotations

import numpy as np
import pytest

from conftest import requires_gpu

from woof.core import ifs_gwd

GRIDS = ("L137", "L69")
DATA = ifs_gwd.KERNEL.parents[3] / "tests" / "data" / "ifs_gwd_oracle"


def _load(grid):
    with np.load(DATA / f"{grid}.npz", allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


@pytest.mark.parametrize("grid", GRIDS)
def test_setup_levels_are_sugwd_and_sugwwms(grid):
    d = _load(grid)
    levels = ifs_gwd.setup_levels(d["in_vah"], d["in_vbh"], d["in_stpre"])
    assert levels == {k: int(d["out_" + k][0]) for k in ("nktopg", "ngwdtop", "ngwdlim", "nlaunch")}
    assert ifs_gwd.wms_timestep(float(d["in_tstep"][0])) == d["out_gtphygwwms"][0]
    # the default reference pressures are the fixture's
    assert ifs_gwd.setup_levels(d["in_vah"], d["in_vbh"]) == levels


def test_constants_are_setup_constants():
    assert ifs_gwd.RPI == np.pi
    assert ifs_gwd.RCPD == 3.5 * ifs_gwd.RD
    assert abs(ifs_gwd.RD - 287.0597) < 1e-4
    # gaw round-trips to the grid length GWDRAG_WMS recovers
    dx = np.array([1.5e3, 9e3, 80e3])
    assert np.allclose(2 * ifs_gwd.RA * np.sqrt(ifs_gwd.RPI * ifs_gwd.gaw_from_dx(dx)), dx, rtol=1e-15)


def test_apply_sso_is_the_implicit_step():
    u, v = np.array([10.0, -3.0]), np.array([0.0, 4.0])
    du, dv = ifs_gwd.apply_sso(u, v, np.array([1e-4, 0.0]), np.array([0.0, -2e-4]), np.array([0.0, 1e-3]), 600.0)
    assert np.allclose(du, [1e-4, (-3.0 / 1.6 + 3.0) / 600.0])
    assert np.allclose(dv, [0.0, ((4.0 - 0.12) / 1.6 - 4.0) / 600.0])


def test_the_kernel_carries_the_openifs_notice():
    head = ifs_gwd.KERNEL.read_text().splitlines()[:4]
    assert any("Apache" in line for line in head) and any("ECMWF" in line for line in head)


@requires_gpu
def test_out_of_bounds_configurations_are_refused():
    d = _load("L69")
    levels = ifs_gwd.setup_levels(d["in_vah"], d["in_vbh"], d["in_stpre"])
    args = [d["in_" + k] for k in ("aph", "ap", "geo", "t", "u", "v", "hstd", "gamma", "theta", "sig")]
    with pytest.raises(ValueError, match="nktopg"):
        ifs_gwd.gwdrag(*args, levels={**levels, "nktopg": 69})
    with pytest.raises(ValueError, match="aph must be"):
        ifs_gwd.gwdrag(args[1], *args[1:], levels=levels)
    with pytest.raises(ValueError, match="nlaunch"):
        ifs_gwd.gwdrag_wms(d["in_t"], d["in_u"], d["in_v"], d["in_ap"], d["in_aph"], d["in_geo"],
                           d["in_gelat"], d["in_gaw"], levels={**levels, "nlaunch": 1}, tstep=450.0)


@requires_gpu
@pytest.mark.parametrize("grid", GRIDS)
def test_word_for_word_against_openifs(grid):
    import cupy as cp
    d = _load(grid)
    levels = ifs_gwd.setup_levels(d["in_vah"], d["in_vbh"], d["in_stpre"])
    sso = ifs_gwd.gwdrag(d["in_aph"], d["in_ap"], d["in_geo"], d["in_t"], d["in_u"], d["in_v"], d["in_hstd"],
                         d["in_gamma"], d["in_theta"], d["in_sig"], levels=levels)
    wms = ifs_gwd.gwdrag_wms(d["in_t"], d["in_u"], d["in_v"], d["in_ap"], d["in_aph"], d["in_geo"],
                             d["in_gelat"], d["in_gaw"], levels=levels, tstep=float(d["in_tstep"][0]))
    bad = {}
    for name, arr in {**sso, **wms}.items():
        ref = d["out_" + ("gamma_out" if name == "gamma" else name)]
        got = cp.asnumpy(arr)
        assert got.shape == ref.shape, name
        n = int((got.view(np.uint64) != ref.view(np.uint64)).sum())
        if n:
            bad[name] = n
    assert not bad, bad
