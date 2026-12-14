"""Opt-in coarser members with a full-resolution control ([ensemble] member_dx_factor)."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from woof.ensemble import coarse_members
from woof.ensemble.request import EnsembleRequest
from woof.static.lambert import LambertGrid


def _grid(nx, ny, dx):
    return LambertGrid(ref_lat=35.3, ref_lon=-97.5, truelat1=25.3, truelat2=45.3, stand_lon=-97.5,
                       dx=dx, dy=dx, e_we=nx + 1, e_sn=ny + 1)


def _raw(nx=60, ny=48, dx=3000.0, time_step=15, domains=1):
    return {"experiment": {"name": "case"},
            "domain": [{"grid_id": number + 1, "nx": nx, "ny": ny, "dx": dx, "time_step": time_step,
                        "radt": 15.0} for number in range(domains)]}


def test_default_request_receipt_has_no_factor_and_the_option_is_recorded_when_set():
    plain = EnsembleRequest(4, recipe="time-lagged")
    assert plain.member_dx_factor is None
    assert "member_dx_factor" not in plain.receipt()
    coarse = EnsembleRequest.from_mapping({"members": 4, "recipe": "time-lagged", "member_dx_factor": 2})
    assert coarse.member_dx_factor == 2
    assert coarse.receipt()["member_dx_factor"] == 2
    assert EnsembleRequest.from_mapping(coarse.receipt()).member_dx_factor == 2


@pytest.mark.parametrize("table, words", [
    ({"members": 4, "member_dx_factor": 2}, "needs an ensemble recipe"),
    ({"members": 1, "recipe": "time-lagged", "member_dx_factor": 2}, "at least two members"),
    ({"members": 4, "recipe": "time-lagged", "member_dx_factor": 1}, "between 2 and"),
    ({"members": 4, "recipe": "time-lagged", "member_dx_factor": 9}, "between 2 and"),
    ({"members": 4, "recipe": "time-lagged", "member_dx_factor": 2.0}, "must be an integer"),
    ({"members": 4, "recipe": "time-lagged", "member_dx_factor": True}, "must be an integer"),
])
def test_bad_factors_are_refused_by_name(table, words):
    with pytest.raises(ValueError, match=words):
        EnsembleRequest.from_mapping(table)


def test_coarse_configuration_scales_spacing_and_clock_and_keeps_the_footprint():
    raw = _raw()
    changed = coarse_members.coarse_configuration(raw, 2)
    domain = changed["domain"][0]
    assert (domain["nx"], domain["ny"], domain["dx"], domain["time_step"]) == (31, 25, 6000.0, 30)
    assert domain["radt"] == 15.0
    assert raw["domain"][0]["nx"] == 60          # the input is not modified
    # The coarse mass points span at least the control's.
    for points in (60, 48, 100, 80, 200, 160, 61):
        for factor in (2, 3, 4):
            coarse = coarse_members.coarse_extent(points, factor)
            assert (coarse - 1) * factor >= points - 1 > (coarse - 2) * factor
    fractional = coarse_members.coarse_configuration(
        {"domain": [{"nx": 60, "ny": 48, "dx": 3000.0, "time_step": 15, "time_step_fract_num": 1,
                     "time_step_fract_den": 3}]}, 3)["domain"][0]
    assert (fractional["time_step"], fractional["time_step_fract_num"], fractional["time_step_fract_den"]) == (45, 3, 3)


def test_nested_configurations_are_refused():
    with pytest.raises(ValueError, match="single-domain root"):
        coarse_members.coarse_configuration(_raw(domains=2), 2)


def test_regrid_reproduces_the_control_coordinates_and_linear_fields():
    control, coarse = _grid(60, 48, 3000.0), _grid(31, 25, 6000.0)
    regrid = coarse_members.CoarseMemberRegrid(coarse, control, array_module=np)
    assert regrid.source_shape == (25, 31) and regrid.target_shape == (48, 60)
    assert regrid.separable_departure_cells < 1e-6
    # The control axis is spanned: nothing is extrapolated beyond the last coarse point.
    assert regrid.edge_extrapolation_cells == 0.0
    latitude, longitude = coarse.latlon_mass()
    assert np.max(np.abs(regrid(latitude) - control.latlon_mass()[0])) < 2e-4
    assert np.max(np.abs(regrid(longitude) - control.latlon_mass()[1])) < 2e-4
    # A field linear in the coarse indices is reproduced exactly up to float32 words.
    j, i = np.mgrid[0:25, 0:31].astype(np.float32)
    plane = 3.0 * i - 2.0 * j + 7.0
    target_j, target_i = np.mgrid[0:48, 0:60].astype(np.float64)
    expected = 3.0 * (target_i - 29.5) / 2 + 15.0 * 3.0 - 2.0 * ((target_j - 23.5) / 2 + 12.0) + 7.0
    assert np.max(np.abs(regrid(plane) - expected)) < 1e-4
    constant = np.full((25, 31), 284.5, np.float32)
    assert np.all(regrid(constant) == np.float32(284.5))
    assert regrid(plane).dtype == np.float32


def test_regrid_propagates_a_missing_value_only_where_it_carries_weight():
    control, coarse = _grid(60, 48, 3000.0), _grid(31, 25, 6000.0)
    regrid = coarse_members.CoarseMemberRegrid(coarse, control, array_module=np)
    plane = np.ones((25, 31), np.float32)
    plane[10, 12] = np.nan
    result = regrid(plane)
    # Coarse row 10 / column 12 carries weight on control rows 18-21 and columns 22-25.
    rows, columns = np.nonzero(np.isnan(result))
    assert set(rows) == {18, 19, 20, 21} and set(columns) == {22, 23, 24, 25} and len(rows) == 16
    assert np.all(result[~np.isnan(result)] == 1.0)
    with pytest.raises(ValueError, match="not on the coarse grid"):
        regrid(np.ones((48, 60), np.float32))


def test_regrid_refuses_a_grid_on_another_projection_plane():
    control = _grid(60, 48, 3000.0)
    rotated = LambertGrid(ref_lat=35.3, ref_lon=-97.5, truelat1=25.3, truelat2=45.3, stand_lon=-90.0,
                          dx=6000.0, dy=6000.0, e_we=32, e_sn=26)
    with pytest.raises(ValueError, match="not axis-aligned"):
        coarse_members.CoarseMemberRegrid(rotated, control, array_module=np)


def test_session_regrids_share_one_coarse_grid_and_name_it_in_the_receipt():
    def inputs(nx, ny, dx, dt):
        run = SimpleNamespace(nx=nx, ny=ny, dx=dx, dt=dt)
        return SimpleNamespace(grid=_grid(nx, ny, dx),
                               experiment=SimpleNamespace(domains=(SimpleNamespace(run=run),)))
    by_id = {0: inputs(60, 48, 3000.0, 15.0), **{member: inputs(31, 25, 6000.0, 30.0) for member in (1, 2, 3)}}
    regrids, receipt = coarse_members.session_regrids(2, (0, 1, 2, 3), by_id, array_module=np)
    assert set(regrids) == {1, 2, 3}
    assert regrids[1] is regrids[2] is regrids[3]
    assert receipt["member_dx_factor"] == 2 and receipt["control_member"] == 0
    assert receipt["coarse_members"] == [1, 2, 3]
    assert receipt["control_grid"] == {"nx": 60, "ny": 48, "dx_m": 3000.0, "time_step_s": 15.0}
    assert receipt["member_grid"] == {"nx": 31, "ny": 25, "dx_m": 6000.0, "time_step_s": 30.0}
    assert receipt["regrid_method"].startswith("bilinear")
    by_id[2] = inputs(20, 16, 9000.0, 45.0)
    with pytest.raises(ValueError, match="not member_dx_factor 2 times"):
        coarse_members.session_regrids(2, (0, 1, 2, 3), by_id, array_module=np)


def test_collector_default_has_no_member_regrid():
    from woof.ensemble.batch_product_output import HeadlineDiagnosticCollector
    assert "member_regrids = {}" in __import__("inspect").getsource(HeadlineDiagnosticCollector.__init__)
