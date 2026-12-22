"""WRF v4.8.x's Fitch induction branch on columns of unequal area
(``fitch_induction_cells``, ``launch_fitch(..., induction=1)``).

Held here:

* WRF's own 4.8.0 branch as the WRF route runs it
  (``wind_fitch_480.fitch_induction_480``, replayed word for word against
  native WRF 4.8.0 by ``tools/wind_mav_wrf471_oracle``): with each column's
  area ``float32(dx)*float32(dx)``, every word of du, dv, qke, POWER and
  THRUST, column by column at the column's own dx (exact mode, where that
  kernel is WRF's words).  WRF 4.8.1's module_wind_fitch.F is byte-identical
  to 4.8.0's.
* induction=0 is the default call, word for word; the induction branch
  only raises the hub speed, and its effect vanishes as the cell grows.
* the refusals.
"""
from __future__ import annotations

import numpy as np
import pytest

from tests.conftest import requires_gpu
from tests.test_windfarm_fitch_cells import random_case

F = np.float32
FIELDS = ("du", "dv", "qke", "power", "thrust")


def run_cells(o, area, *, induction=1):
    import cupy as cp
    from woof.core.windfarm_fitch import launch_fitch

    du, dv, qke = (cp.asarray(o[f"{n}_in"]) for n in ("du", "dv", "qke"))
    diagnostics = {}
    power = launch_fitch(cp.asarray(o["u"]), cp.asarray(o["v"]),
                         cp.asarray(o["z_w"]), o["layout"], du, dv,
                         cell_area=cp.asarray(area), qke=qke, dt=o["dt"],
                         tke_factor=o["factor"], diagnostics=diagnostics,
                         induction=induction)
    out = {"du": cp.asnumpy(du), "dv": cp.asnumpy(dv), "qke": cp.asnumpy(qke),
           "power": cp.asnumpy(power)}
    if induction:
        out["thrust"] = cp.asnumpy(diagnostics["thrust"])
    return out


def run_wrf480(o, column, dx):
    """``fitch_induction_480`` on one column at ``dx``, the turbines of the
    layout's groups expanded one by one in group order."""
    import cupy as cp
    from woof.core.kernels import get_kernel

    lay = o["layout"]
    nz, _, nc = o["u"].shape
    rows = [(int(lay.cell[g]), int(lay.curve[g]), lay.hub_height_m[g],
             lay.rotor_diameter_m[g])
            for g in range(lay.cell.size) for _ in range(int(lay.count[g]))]
    nt = len(rows)
    cell = np.array([r[0] for r in rows])
    curve = np.array([r[1] for r in rows])
    ptr = np.zeros(nc + 1, np.int32)
    np.cumsum(np.bincount(cell, minlength=nc), out=ptr[1:])
    native = np.zeros((3, 100, nt), F)
    tables = (lay.speeds_ms, lay.thrust_coefficient, lay.power_kw)
    for t, c in enumerate(curve):
        for i, table in enumerate(tables):
            native[i, :table.shape[1], t] = table[c]
    nval = lay.nval[curve].astype(np.int32)
    stc2 = lay.thrust_coefficient[curve, nval - 1].astype(F)
    d = lambda a, dt=F: cp.ascontiguousarray(cp.asarray(np.asarray(a, dt)))  # noqa: E731
    u, v = (d(o[n].reshape(nz, nc)) for n in ("u", "v"))
    zw = o["z_w"].reshape(nz + 1, nc)
    dz = d((zw[1:] - zw[:-1]).astype(F))
    du, dv, qke = (d(o[f"{n}_in"].reshape(nz, nc)) for n in ("du", "dv", "qke"))
    adv, tke, tinc = (cp.zeros((nz, nc), F) for _ in range(3))
    power, thrust = cp.zeros(nc, F), cp.zeros(nc, F)
    hubout, turbine = cp.zeros(10 * nt, F), cp.zeros(nt, F)
    block = max(32, 1 << (nz - 1).bit_length())
    get_kernel("wind_fitch_480", "fitch_induction_480")(
        (1,), (block,),
        (d([column], np.int32), d(ptr, np.int32), d(np.arange(nt), np.int32),
         d([r[3] for r in rows]), d([r[2] for r in rows]), d(nval, np.int32),
         *(d(native[i]) for i in range(3)),
         d(lay.standing_thrust[curve]), d(stc2), u, v, dz, d(zw),
         du, dv, qke, adv, power, thrust, tke, tinc, hubout, turbine,
         np.int32(nc), np.int32(nz), np.int32(nt), F(dx), F(o["dt"]),
         F(o["factor"])), shared_mem=nz * 4)
    shape = o["u"].shape
    return {"du": cp.asnumpy(du).reshape(shape), "dv": cp.asnumpy(dv).reshape(shape),
            "qke": cp.asnumpy(qke).reshape(shape),
            "power": cp.asnumpy(power).reshape(1, nc),
            "thrust": cp.asnumpy(thrust).reshape(1, nc)}


def bits(a):
    return np.ascontiguousarray(a).view(np.uint32)


# ---------------------------------------------------------------------------
# no device


def test_cell_length_is_dx_when_the_area_is_dx_squared():
    from woof.core.windfarm_fitch import cell_length

    dx = np.array([3000.0, 937.5, 1234.567, 27000.0, 1e-3, 7.1e4], F)
    assert np.array_equal(bits(cell_length(dx * dx)), bits(dx))
    with pytest.raises(ValueError):
        cell_length(np.array([-1.0]))


def test_the_unit_names_its_sources_and_leaves_the_other_modules():
    from woof.core import windfarm_fitch as wf

    assert wf.module_source() in wf.induction_module_source()
    assert "fitch_induction_cells" in wf.induction_module_source()
    assert "fitch_induction_cells" not in wf.cells_module_source()
    assert len({wf.MODULE_KEY, wf.CELLS_MODULE_KEY,
                wf.INDUCTION_MODULE_KEY}) == 3


# ---------------------------------------------------------------------------
# the device


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("seed", (5, 11))
def test_each_column_is_wrf_480s_induction_branch_at_its_own_dx(seed):
    from woof.wrf_exact import ENABLED

    if not ENABLED:
        pytest.skip("fitch_induction_480 is WRF's words only under GPUWM_WRF_EXACT=1")
    o, dx = random_case(seed=seed)
    got = run_cells(o, dx * dx)
    occupied = 0
    for c in range(dx.size):
        if o["layout"].cell_offsets[c] == o["layout"].cell_offsets[c + 1]:
            continue
        occupied += 1
        want = run_wrf480(o, c, dx[c])
        for field in FIELDS:
            assert np.array_equal(bits(got[field][..., c]),
                                  bits(want[field][..., c])), (seed, c, field)
    assert occupied >= 15
    assert np.count_nonzero(got["power"]) > 5


@requires_gpu
@pytest.mark.gpu
def test_induction_raises_the_hub_speed_and_vanishes_in_a_large_cell():
    o, dx = random_case(seed=7)
    area = dx * dx * F(1.0001)
    original = run_cells(o, area, induction=0)
    induced = run_cells(o, area)
    on = original["power"] > 0
    assert on.sum() > 5
    # A faster free stream below rated makes at least the original's power.
    assert np.all(induced["power"][on] >= original["power"][on] * F(0.999))
    assert np.any(induced["power"] > original["power"])
    big = run_cells(o, area * F(1e8))
    ref = run_cells(o, area * F(1e8), induction=0)
    np.testing.assert_allclose(big["power"], ref["power"], rtol=1e-3, atol=1.0)
    assert np.all(induced["thrust"][~(original["power"] > 0)
                                    & (o["layout"].cell_offsets[1:]
                                       == o["layout"].cell_offsets[:-1])[None]] == 0)


@requires_gpu
@pytest.mark.gpu
def test_induction_zero_is_the_default_call_word_for_word():
    # The v4.7.1 kernel itself is held by its source pin
    # (tests/test_kernel_source_freeze_per_module.py) and its own oracle tests.
    import cupy as cp
    from woof.core.windfarm_fitch import launch_fitch

    o, dx = random_case(seed=3)
    zero = run_cells(o, dx * dx, induction=0)
    du, dv, qke = (cp.asarray(o[f"{n}_in"]) for n in ("du", "dv", "qke"))
    power = launch_fitch(cp.asarray(o["u"]), cp.asarray(o["v"]),
                         cp.asarray(o["z_w"]), o["layout"], du, dv,
                         cell_area=cp.asarray(dx * dx), qke=qke, dt=o["dt"],
                         tke_factor=o["factor"])
    for name, value in (("du", du), ("dv", dv), ("qke", qke), ("power", power)):
        assert np.array_equal(bits(cp.asnumpy(value)), bits(zero[name])), name


@requires_gpu
@pytest.mark.gpu
def test_the_induction_refusals():
    import cupy as cp
    from woof.core.windfarm_fitch import cell_wfdensity, launch_fitch

    o, dx = random_case(seed=3)
    z = cp.zeros_like(cp.asarray(o["u"]))
    zw = cp.asarray(o["z_w"])
    area = cp.asarray(dx * dx)
    with pytest.raises(ValueError, match="unequal area"):
        launch_fitch(z, z, zw, o["layout"], z.copy(), z.copy(), dx=1000.0,
                     induction=1)
    with pytest.raises(ValueError, match="no rho"):
        launch_fitch(z, z, zw, o["layout"], z.copy(), z.copy(),
                     cell_area=area, induction=1, rho=z, diagnostics={})
    with pytest.raises(ValueError, match="dx_cell"):
        launch_fitch(z, z, zw, o["layout"], z.copy(), z.copy(),
                     wfdensity=cp.asarray(cell_wfdensity(area)), induction=1)
    with pytest.raises(ValueError, match="read only by induction=1"):
        launch_fitch(z, z, zw, o["layout"], z.copy(), z.copy(),
                     cell_area=area, dx_cell=area)
    with pytest.raises(ValueError, match="0 or 1"):
        launch_fitch(z, z, zw, o["layout"], z.copy(), z.copy(),
                     cell_area=area, induction=2)


@requires_gpu
@pytest.mark.gpu
def test_the_induction_unit_compiles_within_the_priced_frame():
    import cupy as cp

    from woof.core import windfarm_fitch as wf
    from woof.core.preflight import CHAINED_TRANSLATION_UNIT_FRAMES

    module = wf._induction_module(cp.cuda.Device().id)
    frame = int(cp.cuda.driver.funcGetAttribute(
        cp.cuda.driver.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,
        module.get_function("fitch_induction_cells").ptr))
    priced = CHAINED_TRANSLATION_UNIT_FRAMES["windfarm_fitch_cells_480_composed"]
    assert frame <= priced.max_local_size_bytes
