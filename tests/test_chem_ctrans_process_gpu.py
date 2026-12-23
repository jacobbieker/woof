"""The convection.grell process (chem_conv_tr = 1) through the chem driver's
context: the rows of a WRF package's set, the run's own met and the cumulus
scheme's RAINCV give WRF 4.8.1's words (the oracle columns of
tests/test_chem_ctrans_wrf481_parity.py), on the set's own row order.
"""
from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu
from test_chem_ctrans_wrf481_parity import PACKAGES, ROOT, _engine, _plane
from woof.verify.chem_oracle import load


def _context(package, *, cu_physics, wetscav, aqchem, raincv_on_driver=False):
    import cupy as cp
    from woof.chem_table import load_sets
    from woof.core.chem_context import ChemClock, ChemContext
    from woof.core.chem_ctrans import PACKAGES as WRF

    data = load(ROOT)[package]
    species = WRF[PACKAGES[package]][1]
    chem_in = data["chem_in"]
    nz = chem_in.shape[1] - 1
    table = load_sets([package])
    state = SimpleNamespace(chem=SimpleNamespace())
    for row in table.rows:
        if row.transported:
            n = species.index(row.name) + 1
            setattr(state, row.state_attr, cp.asarray(_engine(chem_in[:, :nz, :, n])))
    met = {k: cp.asarray(_engine(data[k][:, :nz])) for k in
           ("t_phy", "p_phy", "qv", "u_phy", "v_phy")}
    met["z_at_w"] = cp.asarray(_engine(data["z_at_w"]))
    raincv = cp.asarray(_plane(data["raincv"]))
    fields = {}
    if raincv_on_driver:
        state.physics = SimpleNamespace(fields={}, cu_raincv=raincv)
    else:
        fields["cu_raincv"] = raincv
    cfg = SimpleNamespace(chem_sets=package, chem_sources="", cu_physics=cu_physics,
                          chem_conv_tr=1, conv_tr_wetscav=wetscav,
                          conv_tr_aqchem=aqchem, ishallow=0)
    clock = ChemClock(gmt=12.0, julday=172, curr_secs=0.0, ktau=1, dt=float(data["dt"]))
    ctx = ChemContext(state, cfg, table, prep=SimpleNamespace(get=met.get),
                      physics_fields=fields, diag={}, clock=clock)
    return ctx, data, species, nz


@requires_gpu
@pytest.mark.parametrize("package", ["radm2sorg", "gocart_simple"])
@pytest.mark.parametrize("on_driver", [False, True], ids=["fields", "driver"])
def test_the_process_step_is_wrfs_grelldrvct(package, on_driver):
    import cupy as cp
    from woof.core import chem_ctrans

    ctx, data, species, nz = _context(package, cu_physics=1, wetscav=1, aqchem=0,
                                      raincv_on_driver=on_driver)
    chem_ctrans.init(ctx)
    chem_ctrans.step(ctx, float(data["dt"]), 1)
    want = data["chem_ws1"]
    for row in ctx.table.transported:
        n = species.index(row.name) + 1
        got = cp.asnumpy(ctx.field(row))
        expect = _engine(want[:, :nz, :, n])
        assert np.array_equal(got.view(np.uint32), expect.view(np.uint32)), row.name


@requires_gpu
def test_without_a_cumulus_scheme_the_step_changes_nothing():
    import cupy as cp
    from woof.core import chem_ctrans

    ctx, data, species, nz = _context("dust", cu_physics=0, wetscav=1, aqchem=1)
    before = {row.name: cp.asnumpy(ctx.field(row)).copy() for row in ctx.table.transported}
    chem_ctrans.init(ctx)
    chem_ctrans.step(ctx, float(data["dt"]), 1)
    for row in ctx.table.transported:
        assert np.array_equal(cp.asnumpy(ctx.field(row)), before[row.name]), row.name


def test_a_run_without_raincv_is_refused_at_init():
    from woof.core import chem_ctrans
    try:
        import cupy  # noqa: F401
    except ImportError:
        pytest.skip("needs the device facade for the context arrays")
    ctx, _data, _species, _nz = _context("dust", cu_physics=1, wetscav=1, aqchem=1)
    ctx.physics_fields.clear()
    with pytest.raises(ValueError, match="RAINCV"):
        chem_ctrans.init(ctx)


def test_the_step_order_is_chem_drivers():
    from woof.core.chem_context import CHEM_STEP_ORDER
    order = list(CHEM_STEP_ORDER)
    # After dry deposition, vertmx and settling (dry_dep_driver), before the
    # gas and aerosol chemistry (chem_driver.F:1049, 1149, 1242).
    assert order.index("settling.gocart") < order.index("convection.grell")
    assert order.index("convection.grell") < order.index("chem.sulfur")
    assert order.index("convection.grell") < order.index("chem.radm2")
