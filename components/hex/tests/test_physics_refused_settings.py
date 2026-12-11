"""Settings the hex column route accepts and cannot honour are refused by name (refused_settings).

Mechanism from fork jacobbieker/woof PR 302 (Apache-2.0); the rows are the ones checked against this engine.
"""
from __future__ import annotations

import pytest

from woof.hex.physics_suites import PhysicsSelectionRefusal, load_table, resolve_physics


# topo_shading and shadlen were the rows here; they resolve on R1 since d7cef21e2 (woof.hex.topo_shading).
@pytest.mark.parametrize("overrides", [{"irr_ph": "1"}, {"ifire": "2"}])
def test_a_setting_hex_cannot_honour_is_refused_by_name(overrides):
    with pytest.raises(PhysicsSelectionRefusal) as caught:
        resolve_physics("arwen_mpas_column", overrides)
    (key,) = overrides
    assert key in str(caught.value)
    assert "Voronoi" in str(caught.value)


@pytest.mark.parametrize("overrides", [{"slope_rad": "0"}, {"topo_shading": "0"}])
def test_the_off_value_passes(overrides):
    # (WOOF 1.1.7 round 4) an accepted selection is planned by the engine's column seam, which imports CuPy;
    # the sibling tests in test_physics_suites.py skip the same way on a CPU runner
    pytest.importorskip("woof.core.mpas_column_suite")
    (key,) = overrides
    # slope_rad and topo_shading are admitted on hex now (slope_statics, topo_shading), so their rows are gone from
    # the table; an off value must still pass, and a row that is still there must not be the refusal quoted.
    row = load_table()["refused_settings"]["settings"].get(key)
    try:
        resolve_physics("arwen_mpas_column", overrides)
    except PhysicsSelectionRefusal as error:
        # An off value goes on as an engine setting, which the engine's generic column seam plans, and the plan
        # imports the seam's GPU array module.  A process without it (the public CPU battery has no CuPy) stops
        # there, after the setting's own row has passed the value.  THE BREAKAGE (public CI on 0.6.2, both
        # Pythons): this test asserted the plan too, and was red wherever the seam cannot be imported.
        if "could not be imported" not in str(error):
            raise
        assert row is None or row["reason"] not in str(error)
        assert key not in [item.knob for item in error.refusals]


def test_every_row_says_why_and_what_runs_instead():
    for key, row in load_table()["refused_settings"]["settings"].items():
        assert row["reason"].strip() and row["follow_up"].strip(), key
        assert ("refused_values" in row) != ("inactive_values" in row), key


@pytest.mark.parametrize("key,route", [("hailcast_opt", "hailcast_diag_v842"), ("nwp_diagnostics", "nwp_diag_v842"),
                                       ("gsd_diagnostics", "uh_layers"), ("afwa_diag_opt", "afwa_diag_v842")])
@pytest.mark.parametrize("value", ["1", "-1"])
def test_wrfs_end_of_step_diagnostics_are_refused_on_the_column_route_and_point_at_r2(key, route, value):
    # The column seam never calls WRF's end-of-step diagnostics and no R1 stream writes them: accepted, they were inert.
    if key != "hailcast_opt" and value == "-1":
        pytest.skip("-1 is HAILCAST's automatic selector only")
    with pytest.raises(PhysicsSelectionRefusal) as caught:
        resolve_physics("arwen_thompson_column", {key: value})
    assert key in str(caught.value) and route in str(caught.value)


@pytest.mark.parametrize("key", ["hailcast_opt", "nwp_diagnostics", "gsd_diagnostics", "afwa_diag_opt"])
def test_wrfs_end_of_step_diagnostics_off_passes_on_the_column_route(key):
    pytest.importorskip("cupy")  # the plan imports the seam's GPU array module; a CPU-only runner has none
    pytest.importorskip("woof.core.mpas_column_suite")
    resolve_physics("arwen_thompson_column", {key: "0"})
