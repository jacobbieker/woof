"""[hex_amr] C0 and C0b: the table, the refusals by name, arm-time capacity, the global-length pins, and coarsening below the base."""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex import refine_amr as ra

WHEN = [{"all": [{"field": "refl", "op": ">=", "value": 40, "object_km2": 400}]}]


def _raw(**over):
    raw = {"dx_min_km": 3.0, "max_cells": 400000, "patch": {"dx_km": 3.0, "size_km": 800.0}, "when": WHEN}
    raw.update(over)
    return raw


def test_defaults_and_derived_lengths():
    table = ra.resolve(_raw())
    assert table["schema"] == ra.SCHEMA
    assert table["velocity_remap"] == "cell" and table["remap_order"] == 1
    # the default ramp is the AMR warn bound: 32 cells per doubling (2.19 %/cell)
    assert table["transition_cells"] == ra.AMR_WARN_CELLS == ra.doubling_cells(2.19) == 32
    ramp = ra.transition_width_km(table)
    assert 3.0 * 32 < ramp < 6.0 * 32               # cells grow from 3 to 6 km across one doubling
    assert table["margin_km"] == pytest.approx(2.0 * ramp)
    assert table["follow_km"] == 400.0
    assert table["area"] == {"kind": "everywhere"} and table["earliest_s"] == 0.0


@pytest.mark.parametrize("kwargs, words", [
    ({"physics_mode": "exact"}, "exact"),
    ({"local_timestep": True}, "config_local_timestep"),
    ({"mpi_hosts": 2}, "MPI"),
    ({"adaptive_dt": True}, "adaptive_dt"),
    ({"nests_armed": True}, "[hex_nests]"),
])
def test_run_level_refusals_by_name(kwargs, words):
    with pytest.raises(ra.AmrRefusal) as caught:
        ra.resolve(_raw(), **kwargs)
    assert words in str(caught.value)
    # refused before any key is read: a broken table says the same
    with pytest.raises(ra.AmrRefusal) as again:
        ra.resolve({"nonsense": 1}, **kwargs)
    assert words in str(again.value)


@pytest.mark.parametrize("over, words", [
    ({"nest": {}}, "[hex_nests]"),
    ({"release": "stay"}, "[hex_refine]"),
    ({"spline": 1}, "does not have key"),
    ({"patch": {"dx_km": 1.5, "size_km": 800.0}}, "finer than dx_min_km"),
    ({"patch": {"dx_km": 3.0}}, "patch takes exactly"),
    ({"transition_cells": 8}, ">= 24"),
    ({"transition_cells": 300}, "does not fit inside"),
    ({"velocity_remap": "spectral"}, "velocity_remap"),
    ({"remap_order": 3}, "remap_order"),
    ({"remap_order": True}, "remap_order"),
    ({"remap_order": 2.0}, "remap_order"),
    ({"release_fraction": 1.0}, "release_fraction"),
    ({"max_cells": 0}, "max_cells"),
    ({"follow": "yes"}, "follow"),
    ({"when": []}, "when"),
])
def test_table_refusals(over, words):
    with pytest.raises(ra.AmrRefusal) as caught:
        ra.resolve(_raw(**over))
    assert words in str(caught.value)


def test_required_keys():
    for key in ("dx_min_km", "max_cells", "patch"):
        raw = _raw()
        raw.pop(key)
        with pytest.raises(ra.AmrRefusal, match=f"needs {key}"):
            ra.resolve(raw)


def test_capacity_counts_and_card_check():
    table = ra.resolve(_raw(max_cells=100000))
    cap = ra.capacity(table)
    assert (cap["edges"], cap["vertices"], cap["card"]) == (299994, 199996, None)
    # a limited-area base keeps its boundary excess: 1000 cells, 3040 edges, 2041 vertices
    regional = ra.capacity(table, base=(1000, 3040, 2041))
    assert (regional["edges"], regional["vertices"]) == (300040, 200041)
    with pytest.raises(ra.AmrRefusal, match="below the base mesh"):
        ra.capacity(table, base=(200000, 600000, 400000))

    from woof.mpas_mesh import load_sizing

    sizing = load_sizing()
    measured = sizing.measured_cards()
    if not measured:
        pytest.skip("no measured card in mesh-sizing.json")
    card = measured[0]
    fits = card.cells_that_fit(card.sizing_budget_mib / ra.ADAPT_RESIDENT_FACTOR)
    ok = ra.capacity(ra.resolve(_raw(max_cells=fits, card=card.key)), sizing=sizing)
    assert ok["footprint_mib"] <= ok["budget_mib"]
    with pytest.raises(ra.AmrRefusal, match="both resident"):
        ra.capacity(ra.resolve(_raw(max_cells=fits + 1000, card=card.key)), sizing=sizing)
    with pytest.raises(ra.AmrRefusal, match="no card named"):
        ra.capacity(ra.resolve(_raw(card="no-such-card")), sizing=sizing)
    # a budget below the card's fixed term is a refusal by name, not a bare MeshRequestError
    with pytest.raises(ra.AmrRefusal, match="no mesh of ANY"):
        ra.capacity(ra.resolve(_raw(max_cells=1000, card=card.key, budget_mib=1.0)), sizing=sizing)


def _mesh(nominal=3000.0, density=(1.0, 0.25, 1.0 / 256.0)):
    density = np.asarray(density, dtype=np.float32)
    area = (3000.0 / density.astype(np.float64) ** 0.25) ** 2 * math.sqrt(3.0) / 2.0
    return SimpleNamespace(arrays={"nominalMinDc": np.float32(nominal), "meshDensity": density, "areaCell": area})


def test_ramp_spans_every_doubling_to_the_background():
    one = ra.resolve(_raw())
    three = ra.resolve(_raw(patch={"dx_km": 3.0, "size_km": 4000.0}), background_km=24.0)
    assert ra.transition_width_km(three, background_km=24.0) > 6.0 * ra.transition_width_km(one)
    assert three["margin_km"] == pytest.approx(2.0 * ra.transition_width_km(three, background_km=24.0))
    with pytest.raises(ra.AmrRefusal, match="24 km background"):
        ra.resolve(_raw(), background_km=24.0)


def test_epoch_lengths_are_pinned_to_dx_min():
    pins = ra.arm_pins(_mesh(), ra.resolve(_raw()))
    assert pins["config_len_disp_m"] == pins["reference_spacing_m"] == pins["admission_spacing_m"] == 3000.0
    assert pins["meshDensity_max"] == 1.0 and pins["mean_spacing_m"] > 3000.0
    # a base epoch with no cell at dx_min yet is fine: density below 1 everywhere
    ra.check_epoch(_mesh(density=(0.25, 1.0 / 256.0)), 3000.0)
    with pytest.raises(ra.AmrRefusal, match="nominalMinDc is 12000"):
        ra.check_epoch(_mesh(nominal=12000.0), 3000.0)
    with pytest.raises(ra.AmrRefusal, match="meshDensity is 16"):
        ra.check_epoch(_mesh(density=(16.0, 1.0)), 3000.0)
    # a unit-sphere grid file: areas in steradians, the mean spacing comes back in metres
    unit = _mesh()
    unit.arrays["areaCell"] = unit.arrays["areaCell"] / 6371229.0 ** 2
    assert ra.arm_pins(unit, ra.resolve(_raw()))["mean_spacing_m"] == pytest.approx(pins["mean_spacing_m"])
    with pytest.raises(ra.AmrRefusal, match="no nominalMinDc"):
        ra.check_epoch({"meshDensity": np.ones(2)}, 3000.0)


def test_load_table_file(tmp_path):
    path = tmp_path / "amr.toml"
    path.write_text('[hex_amr]\ndx_min_km = 3.0\nmax_cells = 1000\npatch = { dx_km = 4.0, size_km = 900 }\n'
                    '[[hex_amr.when]]\nall = [ { field = "refl", op = ">=", value = 40, object_km2 = 400 } ]\n')
    assert ra.load_table_file(path)["patch"] == {"dx_km": 4.0, "size_km": 900.0}
    with pytest.raises(ra.AmrRefusal, match="exact"):
        ra.load_table_file(path, physics_mode="exact")


QUIET_WHEN = [{"all": [{"field": "refl", "op": "<", "value": 10}]}]


def _quiet(**over):
    quiet = {"dx_km": 60.0, "when": QUIET_WHEN}
    quiet.update(over)
    return quiet


def test_quiet_coarsens_below_the_base_without_a_patch():
    raw = {"dx_min_km": 15.0, "max_cells": 400000, "dx_max_km": 60.0, "quiet": _quiet()}
    table = ra.resolve(raw, background_km=15.0, cumulus="grell_freitas")
    quiet = table["quiet"]
    assert table["patch"] is None and table["when"] is None
    assert quiet["ramp_km"] == pytest.approx(ra.ramp_km(15.0, 60.0, 32))
    # two doublings at 32 cells each, cells growing from 15 to 60 km: about (60 - 15) * 32 / ln 2 km
    assert 1900.0 < quiet["ramp_km"] < 2300.0
    assert quiet["min_size_km"] == pytest.approx(3.0 * quiet["ramp_km"])
    assert quiet["ladder_max_rate"] == 4 and quiet["release_fraction"] == 0.6
    # without the base spacing the ramp is the one-doubling floor (patch generation re-checks)
    assert ra.resolve(raw)["quiet"]["ramp_km"] == pytest.approx(ra.ramp_km(30.0, 60.0, 32))


def test_refine_and_quiet_together():
    table = ra.resolve(_raw(patch={"dx_km": 3.0, "size_km": 2000.0}, dx_max_km=48.0, quiet=_quiet(dx_km=48.0)),
                       background_km=12.0)
    assert table["patch"]["dx_km"] == 3.0 and table["quiet"]["dx_km"] == 48.0
    assert table["quiet"]["ladder_max_rate"] == 8            # 48 / 3 = 16, capped at the default 8


@pytest.mark.parametrize("over, kwargs, words", [
    ({"dx_max_km": 60.0, "patch": {"dx_km": 15.0, "size_km": 4000.0}, "when": WHEN}, {},
     "needs a [hex_amr.quiet]"),
    ({"quiet": _quiet()}, {}, "needs dx_max_km"),
    ({"dx_max_km": 30.0, "quiet": _quiet()}, {}, "coarser than dx_max_km"),
    ({"dx_max_km": 60.0, "quiet": _quiet(dx_km=12.0)}, {"background_km": 15.0}, "not coarser than the base"),
    ({"dx_max_km": 60.0, "quiet": _quiet(spline=1)}, {}, "does not have key"),
    ({"dx_max_km": 60.0, "quiet": {"dx_km": 60.0}}, {}, "needs when"),
    ({"dx_max_km": 60.0, "quiet": _quiet(when=WHEN)}, {}, "stays below"),
    ({"dx_max_km": 60.0, "quiet": _quiet(release_fraction=1.5)}, {}, "release_fraction"),
    ({"dx_max_km": 60.0, "quiet": _quiet(sustain_looks=0)}, {}, "sustain_looks"),
    ({"dx_max_km": 60.0, "quiet": _quiet(min_size_km=500.0)}, {"background_km": 15.0}, "min_size_km 500"),
    ({"dx_max_km": 60.0, "quiet": _quiet(area={"circle": {"lat": 0, "lon": -140, "radius_km": 1500}})},
     {"background_km": 15.0}, "narrowest"),
    ({"dx_max_km": 60.0, "quiet": _quiet()}, {"background_km": 15.0, "cumulus": "off"}, "cumulus scheme off"),
])
def test_quiet_refusals(over, kwargs, words):
    raw = {"dx_min_km": 15.0, "max_cells": 400000, **over}
    with pytest.raises(ra.AmrRefusal) as caught:
        ra.resolve(raw, **kwargs)
    assert words in str(caught.value)


def test_quiet_area_and_cumulus_that_fit():
    big = {"box": {"south": -45.0, "north": 45.0, "west": -180.0, "east": -20.0}}
    raw = {"dx_min_km": 15.0, "max_cells": 400000, "dx_max_km": 60.0, "quiet": _quiet(area=big)}
    assert ra.resolve(raw, background_km=15.0, cumulus="ntiedtke")["quiet"]["area"]["kind"] == "box"
    # a convection-permitting base may thin inside the grey zone with no cumulus scheme
    raw = {"dx_min_km": 3.0, "max_cells": 400000, "dx_max_km": 9.0, "quiet": _quiet(dx_km=9.0)}
    assert ra.resolve(raw, background_km=3.0, cumulus="off")["quiet"]["dx_km"] == 9.0


def test_ramp_and_ladder_helpers():
    assert ra.ramp_km(3.0, 6.0, 46) == pytest.approx(ra.ramp_km(6.0, 3.0, 46))
    assert ra.ramp_km(3.0, 3.0, 46) == pytest.approx(ra.ramp_km(3.0, 6.0, 46))   # at least one doubling
    assert ra.ladder_max_rate(3.0, None) == 8
    assert [ra.ladder_max_rate(15.0, d) for d in (15.0, 29.0, 30.0, 60.0, 240.0)] == [1, 1, 2, 4, 8]
    assert ra.ladder_max_rate(3.0, 48.0, cap=32) == 16


def test_density_floor_at_dx_max():
    ra.check_epoch(_mesh(nominal=15000.0, density=(1.0, (15.0 / 60.0) ** 4)), 15000.0, 60000.0)
    with pytest.raises(ra.AmrRefusal, match="coarser than dx_max"):
        ra.check_epoch(_mesh(nominal=15000.0, density=(1.0, (15.0 / 120.0) ** 4)), 15000.0, 60000.0)


def test_input_nits_refuse_or_default():
    # background_km of the wrong type is a refusal, not a ValueError; mpi_hosts None means one host
    for bad in ("abc", [1], True, float("nan"), -3.0):
        with pytest.raises(ra.AmrRefusal, match="background_km"):
            ra.resolve(_raw(), background_km=bad)
    assert ra.run_refusal(mpi_hosts=None) is None


def test_c0b_review_edges():
    raw = {"dx_min_km": 15.0, "max_cells": 400000, "dx_max_km": 60.0, "quiet": _quiet()}
    table = ra.resolve(raw, background_km=15.0)
    with pytest.raises(ra.AmrRefusal, match="no patch"):
        ra.transition_width_km(table)
    with pytest.raises(ra.AmrRefusal, match="quiet.when"):
        ra.resolve({**raw, "when": WHEN})
    for off in (False, 0, "OFF", " none ", "false"):
        with pytest.raises(ra.AmrRefusal, match="cumulus scheme off"):
            ra.resolve(raw, background_km=15.0, cumulus=off)
    assert "whole number" in ra.run_refusal(mpi_hosts="x")
    assert "MPI hosts" in ra.run_refusal(mpi_hosts="2")
    for on in (True, "ntiedtke"):
        assert ra.resolve(raw, background_km=15.0, cumulus=on)["dx_max_km"] == 60.0
    wrapped = ra._area_extent_km({"kind": "box", "south": -10.0, "north": 10.0, "west": 170.0, "east": -170.0})
    assert 2000.0 < wrapped < 2300.0
    # a box is as narrow as its poleward edge; a polygon across the dateline is measured the short way
    tall = ra._area_extent_km({"kind": "box", "south": -80.0, "north": 80.0, "west": 0.0, "east": 10.0})
    assert 150.0 < tall < 250.0
    across = ra._area_extent_km({"kind": "polygon", "corners": [[-10.0, 170.0], [10.0, 170.0], [10.0, -170.0],
                                                                [-10.0, -170.0]]})
    assert 2000.0 < across < 2300.0
    # an area holding two ramps but not three takes the whole area as its least quiet patch
    width = ra.ramp_km(15.0, 60.0, 32)
    radius = 1.25 * width
    fit = ra.resolve({**raw, "quiet": _quiet(area={"circle": {"lat": 0, "lon": -140, "radius_km": radius}})},
                     background_km=15.0)
    assert fit["quiet"]["min_size_km"] == pytest.approx(2.5 * width)


def test_amr_ramp_bounds_and_near_miss_margin():
    assert (ra.AMR_WARN_CELLS, ra.AMR_REFUSE_CELLS) == (32, 24)
    assert ra.resolve({**_raw(), "transition_cells": 24})["transition_cells"] == 24
    with pytest.raises(ra.AmrRefusal, match=">= 24"):
        ra.resolve({**_raw(), "transition_cells": 23})
    assert ra.resolve(_raw())["near_miss_margin"] == 0.1
    assert ra.resolve({**_raw(), "near_miss_margin": 0})["near_miss_margin"] == 0.0
    for bad in (1.0, -0.1, True, "0.1"):
        with pytest.raises(ra.AmrRefusal, match="near_miss_margin"):
            ra.resolve({**_raw(), "near_miss_margin": bad})
